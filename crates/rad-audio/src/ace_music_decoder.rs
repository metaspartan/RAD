use anyhow::{anyhow, Result};
use rad_core::arch::ops_ext;
use rad_core::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, upload_f32, GpuLinear, LinearFormat, WeightSource};
use rad_hip::{DevBuf, HipStream};
use rayon::prelude::*;
use std::f64::consts::PI;
use std::path::Path;
use std::time::Instant;

const BLOCK_SPECS: [(&str, usize, usize); 8] = [
    ("pre_split_block", 1, 1),
    ("decoder_stream.0", 2, 2),
    ("decoder_stream.1", 2, 2),
    ("decoder_stream.2", 1, 2),
    ("decoder_stream.3", 1, 2),
    ("decoder_stream.4", 1, 4),
    ("decoder_stream.5", 1, 2),
    ("decoder_stream.6", 1, 2),
];

pub struct AceDecoderConfig {
    pub width: usize,
    pub latent_channels: usize,
    pub fft_size: usize,
    pub hop_size: usize,
    pub samples_per_latent: usize,
    pub chunk_frames: usize,
    pub chunk_overlap: usize,
}

impl Default for AceDecoderConfig {
    fn default() -> Self {
        Self {
            width: 128,
            latent_channels: 128,
            fft_size: 4096,
            hop_size: 480,
            samples_per_latent: 1920,
            chunk_frames: 128,
            chunk_overlap: 32,
        }
    }
}

impl AceDecoderConfig {
    pub fn load(path: &Path) -> Self {
        let mut cfg = Self::default();
        if let Ok(txt) = std::fs::read_to_string(path) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
                if let Some(x) = v.get("width").and_then(|x| x.as_u64()) { cfg.width = x as usize; }
                if let Some(x) = v.get("latent_channels").and_then(|x| x.as_u64()) { cfg.latent_channels = x as usize; }
                if let Some(x) = v.get("fft_size").and_then(|x| x.as_u64()) { cfg.fft_size = x as usize; }
                if let Some(x) = v.get("hop_size").and_then(|x| x.as_u64()) { cfg.hop_size = x as usize; }
                if let Some(x) = v.get("samples_per_latent").and_then(|x| x.as_u64()) { cfg.samples_per_latent = x as usize; }
                if let Some(x) = v.get("chunk_frames").and_then(|x| x.as_u64()) { cfg.chunk_frames = x as usize; }
                if let Some(x) = v.get("chunk_overlap").and_then(|x| x.as_u64()) { cfg.chunk_overlap = x as usize; }
            }
        }
        cfg
    }
}

pub fn permute_nhwc_conv2d(raw: &[f32], cout: usize, kt: usize, kf: usize, cin: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; cout * cin * kt * kf];
    for co in 0..cout {
        for ti in 0..kt {
            for fi in 0..kf {
                let src_base = ((co * kt + ti) * kf + fi) * cin;
                for ci in 0..cin {
                    let dst_idx = (((co * cin + ci) * kt + ti) * kf) + fi;
                    out[dst_idx] = raw[src_base + ci];
                }
            }
        }
    }
    out
}

pub fn axis_taps(stride: usize) -> Vec<(usize, Vec<usize>)> {
    if stride == 1 {
        return vec![(0, vec![2, 1, 0])];
    }
    let pad = stride / 2;
    (0..stride)
        .map(|phase| {
            let slot = (phase + pad) % stride;
            let taps = if phase < pad {
                vec![phase + pad + stride, phase + pad]
            } else {
                vec![phase + pad, phase + pad - stride]
            };
            (slot, taps)
        })
        .collect()
}

pub fn build_phase_upsample_kernel(
    raw: &[f32],
    cout: usize,
    kt_raw: usize,
    kf_raw: usize,
    cin: usize,
    st: usize,
    sf: usize,
) -> (Vec<f32>, usize, usize, usize) {
    let t_taps = axis_taps(st);
    let f_taps = axis_taps(sf);
    let kt = t_taps[0].1.len();
    let kf = f_taps[0].1.len();
    let cout_up = cout * st * sf;
    let mut out = vec![0.0f32; cout_up * cin * kt * kf];
    for &(slot_t, ref taps_t) in &t_taps {
        for &(slot_f, ref taps_f) in &f_taps {
            for co in 0..cout {
                let row = slot_f + sf * (slot_t + st * co);
                for (tt, &idx_t) in taps_t.iter().enumerate() {
                    for (tf, &idx_f) in taps_f.iter().enumerate() {
                        let src_base = ((co * kt_raw + idx_t) * kf_raw + idx_f) * cin;
                        for ci in 0..cin {
                            let dst_idx = (((row * cin + ci) * kt + tt) * kf) + tf;
                            out[dst_idx] = raw[src_base + ci];
                        }
                    }
                }
            }
        }
    }
    (out, cout_up, kt, kf)
}

pub fn snake_beta_1d(x: &[f32], rows: usize, c: usize, alpha: &[f32], inv_beta: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * c];
    out.par_chunks_mut(c).enumerate().for_each(|(r, dst)| {
        let src = &x[r * c..(r + 1) * c];
        for ch in 0..c {
            let v = src[ch];
            let s = (v * alpha[ch]).sin();
            dst[ch] = v + inv_beta[ch] * s * s;
        }
    });
    out
}

pub fn snake_beta_2d(x: &[f32], c: usize, t: usize, f: usize, alpha: &[f32], inv_beta: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; c * t * f];
    let hw = t * f;
    out.par_chunks_mut(hw).enumerate().for_each(|(ch, dst_ch)| {
        let src_ch = &x[ch * hw..(ch + 1) * hw];
        for ti in 0..t {
            let row = ti * f;
            for fi in 0..f {
                let v = src_ch[row + fi];
                let s = (v * alpha[fi]).sin();
                dst_ch[row + fi] = v + inv_beta[fi] * s * s;
            }
        }
    });
    out
}

struct DecoderBlock {
    alpha: DevBuf,
    inv_beta: DevBuf,
    conv1_w: DevBuf,
    conv1_b: DevBuf,
    upsample_w: DevBuf,
    shortcut_w: DevBuf,
    bias: DevBuf,
    cin: usize,
    cout: usize,
    cout_up: usize,
    kt_up: usize,
    kf_up: usize,
    st: usize,
    sf: usize,
}

struct FftPlan {
    n: usize,
    bitrev: Vec<usize>,
    twiddles: Vec<Vec<(f32, f32)>>,
}

impl FftPlan {
    fn new(n: usize) -> Self {
        let mut bitrev = vec![0usize; n];
        let bits = n.trailing_zeros();
        for i in 0..n {
            bitrev[i] = i.reverse_bits() >> (usize::BITS - bits);
        }
        let mut twiddles = Vec::new();
        let mut len = 2usize;
        while len <= n {
            let half = len >> 1;
            let mut stage = Vec::with_capacity(half);
            for k in 0..half {
                let ang = 2.0 * PI * (k as f64) / (len as f64);
                stage.push((ang.cos() as f32, ang.sin() as f32));
            }
            twiddles.push(stage);
            len <<= 1;
        }
        Self { n, bitrev, twiddles }
    }

    fn ifft_inplace(&self, re: &mut [f32], im: &mut [f32]) {
        let n = self.n;
        for i in 0..n {
            let j = self.bitrev[i];
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2usize;
        for stage in &self.twiddles {
            let half = len >> 1;
            let mut i = 0usize;
            while i < n {
                for k in 0..half {
                    let (w_re, w_im) = stage[k];
                    let u_re = re[i + k];
                    let u_im = im[i + k];
                    let r2 = re[i + k + half];
                    let i2 = im[i + k + half];
                    let v_re = r2 * w_re - i2 * w_im;
                    let v_im = r2 * w_im + i2 * w_re;
                    re[i + k] = u_re + v_re;
                    im[i + k] = u_im + v_im;
                    re[i + k + half] = u_re - v_re;
                    im[i + k + half] = u_im - v_im;
                }
                i += len;
            }
            len <<= 1;
        }
        let inv_n = 1.0f32 / (n as f32);
        for i in 0..n {
            re[i] *= inv_n;
        }
    }
}

pub struct AceMusicDecoder {
    pub cfg: AceDecoderConfig,
    act_alpha: DevBuf,
    act_inv_beta: DevBuf,
    act2_alpha: DevBuf,
    act2_inv_beta: DevBuf,
    bn_conv1: GpuLinear,
    bn_conv2: GpuLinear,
    bn_shortcut: GpuLinear,
    blocks: Vec<DecoderBlock>,
    out_w: DevBuf,
    out_b: DevBuf,
    hann: Vec<f32>,
    fft_plan: FftPlan,
    stream: HipStream,
}

unsafe impl Send for AceMusicDecoder {}
unsafe impl Sync for AceMusicDecoder {}

impl AceMusicDecoder {
    pub fn load(dir: &Path, stream: HipStream) -> Result<Self> {
        let cfg = AceDecoderConfig::load(&dir.join("config.json"));
        let wpath = dir.join("weights.safetensors");
        if !wpath.is_file() {
            return Err(anyhow!("missing ace-music decoder weights: {}", wpath.display()));
        }
        let src = WeightSource::open(&wpath)?;
        let act_alpha = src.load_f32_dev("bottleneck_block.act.alpha")?;
        let act_inv_beta = src.load_f32_dev("bottleneck_block.act.inverse_beta")?;
        let act2_alpha = src.load_f32_dev("bottleneck_block.act2.alpha")?;
        let act2_inv_beta = src.load_f32_dev("bottleneck_block.act2.inverse_beta")?;
        let bn_conv1 = src.load_linear_gpu(
            "bottleneck_block.conv1.weight",
            Some("bottleneck_block.conv1.bias"),
            LinearFormat::F32,
        )?;
        let bn_conv2 = src.load_linear_gpu(
            "bottleneck_block.conv2.weight",
            Some("bottleneck_block.conv2.bias"),
            LinearFormat::F32,
        )?;
        let bn_shortcut = src.load_linear_gpu(
            "bottleneck_block.shortcut.weight",
            Some("bottleneck_block.shortcut.bias"),
            LinearFormat::F32,
        )?;

        let mut blocks = Vec::with_capacity(8);
        for &(name, st, sf) in &BLOCK_SPECS {
            let alpha = src.load_f32_dev(&format!("{name}.act.alpha"))?;
            let inv_beta = src.load_f32_dev(&format!("{name}.act.inverse_beta"))?;
            let c1_sh = src.tensor_shape(&format!("{name}.conv1.weight"))?;
            let cout = c1_sh[0];
            let kt1 = c1_sh[1];
            let kf1 = c1_sh[2];
            let cin = c1_sh[3];
            let c1_raw = src.load_f32(&format!("{name}.conv1.weight"))?;
            let c1_oihw = permute_nhwc_conv2d(&c1_raw, cout, kt1, kf1, cin);
            let conv1_w = upload_f32(&c1_oihw)?;
            let conv1_b = src.load_f32_dev(&format!("{name}.conv1.bias"))?;

            let tc_sh = src.tensor_shape(&format!("{name}.transposed_conv.weight"))?;
            let tc_raw = src.load_f32(&format!("{name}.transposed_conv.weight"))?;
            let (up_oihw, cout_up, kt_up, kf_up) =
                build_phase_upsample_kernel(&tc_raw, tc_sh[0], tc_sh[1], tc_sh[2], tc_sh[3], st, sf);
            let upsample_w = upload_f32(&up_oihw)?;

            let proj_raw = src.load_f32(&format!("{name}.projection.weight"))?;
            let shortcut_w = upload_f32(&proj_raw)?;
            let tc_b = src.load_f32(&format!("{name}.transposed_conv.bias"))?;
            let proj_b = src.load_f32(&format!("{name}.projection.bias"))?;
            let bias_v: Vec<f32> = tc_b.iter().zip(proj_b.iter()).map(|(&a, &b)| a + b).collect();
            let bias = upload_f32(&bias_v)?;

            blocks.push(DecoderBlock {
                alpha,
                inv_beta,
                conv1_w,
                conv1_b,
                upsample_w,
                shortcut_w,
                bias,
                cin,
                cout,
                cout_up,
                kt_up,
                kf_up,
                st,
                sf,
            });
        }

        let out_sh = src.tensor_shape("output_conv.weight")?;
        let out_raw = src.load_f32("output_conv.weight")?;
        let out_oihw = permute_nhwc_conv2d(&out_raw, out_sh[0], out_sh[1], out_sh[2], out_sh[3]);
        let out_w = upload_f32(&out_oihw)?;
        let out_b = src.load_f32_dev("output_conv.bias")?;

        let n_fft = cfg.fft_size;
        let hann: Vec<f32> = (0..n_fft)
            .map(|i| (0.5 - 0.5 * (2.0 * PI * (i as f64) / (n_fft as f64)).cos()) as f32)
            .collect();
        let fft_plan = FftPlan::new(n_fft);

        Ok(Self {
            cfg,
            act_alpha,
            act_inv_beta,
            act2_alpha,
            act2_inv_beta,
            bn_conv1,
            bn_conv2,
            bn_shortcut,
            blocks,
            out_w,
            out_b,
            hann,
            fft_plan,
            stream,
        })
    }

    fn run_conv2d_ptr(
        &self,
        x_ptr: *const f32,
        w: &DevBuf,
        b: Option<&DevBuf>,
        y_ptr: *mut f32,
        cin: usize,
        cout: usize,
        hin: usize,
        win: usize,
        hout: usize,
        wout: usize,
        kh: usize,
        kw: usize,
        pad: usize,
    ) {
        let b_ptr = b.map(|bb| bb.ptr as *const f32).unwrap_or(std::ptr::null());
        unsafe {
            ops_ext::rad_ace_conv2d(
                self.stream,
                x_ptr,
                w.ptr as *const f32,
                b_ptr,
                y_ptr,
                cin as i32,
                cout as i32,
                hin as i32,
                win as i32,
                hout as i32,
                wout as i32,
                kh as i32,
                kw as i32,
                1,
                pad as i32,
            );
        }
    }

    fn run_block_gpu(
        &self,
        blk: &DecoderBlock,
        x_ptr: *const f32,
        t: usize,
        f: usize,
        d_sc: &DevBuf,
        d_h1: &DevBuf,
        d_h2: &DevBuf,
        d_up: &DevBuf,
        d_out: &DevBuf,
    ) -> (usize, usize) {
        self.run_conv2d_ptr(
            x_ptr,
            &blk.shortcut_w,
            None,
            d_sc.ptr as *mut f32,
            blk.cin,
            blk.cout,
            t,
            f,
            t,
            f,
            1,
            1,
            0,
        );
        unsafe {
            ops_ext::rad_ace_snake_beta_2d(
                self.stream,
                x_ptr,
                blk.alpha.ptr as *const f32,
                blk.inv_beta.ptr as *const f32,
                d_h1.ptr as *mut f32,
                (blk.cin * t) as i32,
                f as i32,
            );
        }
        self.run_conv2d_ptr(
            d_h1.ptr as *const f32,
            &blk.conv1_w,
            Some(&blk.conv1_b),
            d_h2.ptr as *mut f32,
            blk.cin,
            blk.cout,
            t,
            f,
            t,
            f,
            3,
            3,
            1,
        );
        unsafe {
            ops_ext::rad_ace_snake_beta_2d(
                self.stream,
                d_h2.ptr as *const f32,
                blk.alpha.ptr as *const f32,
                blk.inv_beta.ptr as *const f32,
                d_h2.ptr as *mut f32,
                (blk.cout * t) as i32,
                f as i32,
            );
        }
        let t_up = if blk.st == 1 { t } else { t + 1 };
        let f_up = if blk.sf == 1 { f } else { f + 1 };
        self.run_conv2d_ptr(
            d_h2.ptr as *const f32,
            &blk.upsample_w,
            None,
            d_up.ptr as *mut f32,
            blk.cout,
            blk.cout_up,
            t,
            f,
            t_up,
            f_up,
            blk.kt_up,
            blk.kf_up,
            1,
        );
        unsafe {
            ops_ext::rad_ace_phase_upsample_add(
                self.stream,
                d_up.ptr as *const f32,
                d_sc.ptr as *const f32,
                blk.bias.ptr as *const f32,
                d_out.ptr as *mut f32,
                blk.cout as i32,
                t as i32,
                f as i32,
                t_up as i32,
                f_up as i32,
                blk.st as i32,
                blk.sf as i32,
            );
        }
        let (t_out, f_out) = (t * blk.st, f * blk.sf);
        (t_out, f_out)
    }
}

struct DecoderChunkScratch {
    d_in: DevBuf,
    d_in_s1: DevBuf,
    d_sc_bn: DevBuf,
    d_h1_bn: DevBuf,
    d_h2_bn: DevBuf,
    d_xq: DevBuf,
    d_buf_a: DevBuf,
    d_buf_b: DevBuf,
    d_sc: DevBuf,
    d_h1: DevBuf,
    d_h2: DevBuf,
    d_up: DevBuf,
    d_pre: DevBuf,
    d_spec: DevBuf,
}

impl AceMusicDecoder {
    fn alloc_chunk_scratch(&self, max_t: usize) -> Result<DecoderChunkScratch> {
        let d_lat = self.cfg.latent_channels;
        let bn_dim = self.bn_conv1.n_out;
        let mut max_io = (bn_dim / 8) * max_t * 8;
        let mut max_up = 0usize;
        let mut pre_elems = 0usize;
        let mut tt = max_t;
        let mut ff = 8usize;
        for (bi, blk) in self.blocks.iter().enumerate() {
            let in_sz = blk.cin * tt * ff;
            let mid_sz = blk.cout * tt * ff;
            let t_up = if blk.st == 1 { tt } else { tt + 1 };
            let f_up = if blk.sf == 1 { ff } else { ff + 1 };
            let up_sz = blk.cout_up * t_up * f_up;
            let out_sz = blk.cout * (tt * blk.st) * (ff * blk.sf);
            max_io = max_io.max(in_sz).max(mid_sz).max(out_sz);
            max_up = max_up.max(up_sz);
            tt *= blk.st;
            ff *= blk.sf;
            if bi == 0 {
                pre_elems = out_sz;
            }
        }
        let spec_len = 2 * (max_t * 4) * (self.cfg.fft_size / 2);
        Ok(DecoderChunkScratch {
            d_in: dev_alloc(max_t * d_lat * 4)?,
            d_in_s1: dev_alloc(max_t * d_lat * 4)?,
            d_sc_bn: dev_alloc(max_t * bn_dim * 4)?,
            d_h1_bn: dev_alloc(max_t * bn_dim * 4)?,
            d_h2_bn: dev_alloc(max_t * bn_dim * 4)?,
            d_xq: dev_alloc(max_t * (bn_dim / 32).max(1) * 40)?,
            d_buf_a: dev_alloc(max_io * 4)?,
            d_buf_b: dev_alloc(max_io * 4)?,
            d_sc: dev_alloc(max_io * 4)?,
            d_h1: dev_alloc(max_io * 4)?,
            d_h2: dev_alloc(max_io * 4)?,
            d_up: dev_alloc(max_up * 4)?,
            d_pre: dev_alloc(pre_elems * 4)?,
            d_spec: dev_alloc(spec_len * 4)?,
        })
    }

    fn decode_chunk(&self, latents: &[f32], t_frames: usize, sc: &mut DecoderChunkScratch, gpu_secs: &mut f64, istft_secs: &mut f64) -> Result<Vec<f32>> {
        let tg0 = Instant::now();
        let d_lat = self.cfg.latent_channels;
        let bn_dim = self.bn_conv1.n_out;
        let c_2d = bn_dim / 8;
        let in_raw = unsafe { std::slice::from_raw_parts(latents.as_ptr() as *const u8, t_frames * d_lat * 4) };
        dev_copy_from(&mut sc.d_in, in_raw, Some(self.stream))?;
        self.bn_shortcut.matmul(self.stream, sc.d_in.ptr as *const f32, sc.d_xq.ptr, sc.d_sc_bn.ptr as *mut f32, t_frames)?;
        unsafe {
            ops_ext::rad_ace_snake_beta_2d(
                self.stream,
                sc.d_in.ptr as *const f32,
                self.act_alpha.ptr as *const f32,
                self.act_inv_beta.ptr as *const f32,
                sc.d_in_s1.ptr as *mut f32,
                t_frames as i32,
                d_lat as i32,
            );
        }
        self.bn_conv1.matmul(self.stream, sc.d_in_s1.ptr as *const f32, sc.d_xq.ptr, sc.d_h1_bn.ptr as *mut f32, t_frames)?;
        unsafe {
            ops_ext::rad_ace_snake_beta_2d(
                self.stream,
                sc.d_h1_bn.ptr as *const f32,
                self.act2_alpha.ptr as *const f32,
                self.act2_inv_beta.ptr as *const f32,
                sc.d_h1_bn.ptr as *mut f32,
                t_frames as i32,
                bn_dim as i32,
            );
        }
        self.bn_conv2.matmul(self.stream, sc.d_h1_bn.ptr as *const f32, sc.d_xq.ptr, sc.d_h2_bn.ptr as *mut f32, t_frames)?;
        unsafe {
            ops_ext::rad_ace_bn_add_transpose(
                self.stream,
                sc.d_h2_bn.ptr as *const f32,
                sc.d_sc_bn.ptr as *const f32,
                sc.d_buf_a.ptr as *mut f32,
                t_frames as i32,
                c_2d as i32,
                8,
            );
        }

        let (t0, f0) = self.run_block_gpu(&self.blocks[0], sc.d_buf_a.ptr as *const f32, t_frames, 8, &sc.d_sc, &sc.d_h1, &sc.d_h2, &sc.d_up, &sc.d_buf_b);
        let pre_elems = self.blocks[0].cout * t0 * f0;
        let half_elems = pre_elems / 2;
        unsafe {
            rad_hip::hipMemcpyAsync(sc.d_pre.ptr, sc.d_buf_b.ptr, pre_elems * 4, 3, self.stream);
        }

        let spec_len = 2 * (t_frames * 4) * (self.cfg.fft_size / 2);
        let mut stereo_spec: [Vec<f32>; 2] = [vec![0.0f32; spec_len], vec![0.0f32; spec_len]];

        for side in 0..2 {
            let mut ct = t0;
            let mut cf = f0;
            let mut cur_ptr = unsafe { (sc.d_pre.ptr as *const f32).add(side * half_elems) };
            let mut dst_is_a = true;
            for bi in 1..self.blocks.len() {
                let dst = if dst_is_a { &sc.d_buf_a } else { &sc.d_buf_b };
                let (nt, nf) = self.run_block_gpu(&self.blocks[bi], cur_ptr, ct, cf, &sc.d_sc, &sc.d_h1, &sc.d_h2, &sc.d_up, dst);
                cur_ptr = dst.ptr as *const f32;
                dst_is_a = !dst_is_a;
                ct = nt;
                cf = nf;
            }
            unsafe {
                ops_ext::rad_ace_conv2d_small_cout(
                    self.stream,
                    cur_ptr,
                    self.out_w.ptr as *const f32,
                    self.out_b.ptr as *const f32,
                    sc.d_spec.ptr as *mut f32,
                    self.cfg.width as i32,
                    2,
                    ct as i32,
                    cf as i32,
                    7,
                    7,
                    3,
                );
                rad_hip::hipStreamSynchronize(self.stream);
            }
            let raw = unsafe {
                std::slice::from_raw_parts_mut(stereo_spec[side].as_mut_ptr() as *mut u8, spec_len * 4)
            };
            dev_copy_to_host(&sc.d_spec, raw)?;
        }
        *gpu_secs += tg0.elapsed().as_secs_f64();

        let ti0 = Instant::now();
        let n_stft = t_frames * 4;
        let n_bins_half = self.cfg.fft_size / 2;
        let out_samples = t_frames * self.cfg.samples_per_latent;
        let (left_pcm, right_pcm) = rayon::join(
            || {
                istft_centered_fast(
                    &stereo_spec[0],
                    n_stft,
                    n_bins_half,
                    self.cfg.hop_size,
                    &self.hann,
                    &self.fft_plan,
                    out_samples,
                )
            },
            || {
                istft_centered_fast(
                    &stereo_spec[1],
                    n_stft,
                    n_bins_half,
                    self.cfg.hop_size,
                    &self.hann,
                    &self.fft_plan,
                    out_samples,
                )
            },
        );
        let mut interleaved = vec![0.0f32; out_samples * 2];
        for i in 0..out_samples {
            interleaved[i * 2] = left_pcm[i];
            interleaved[i * 2 + 1] = right_pcm[i];
        }
        *istft_secs += ti0.elapsed().as_secs_f64();
        Ok(interleaved)
    }

    pub fn decode_latents(&self, latents: &[f32], total_frames: usize) -> Result<Vec<f32>> {
        if total_frames == 0 {
            return Ok(Vec::new());
        }
        let d_lat = self.cfg.latent_channels;
        let chunk = self.cfg.chunk_frames;
        let overlap = self.cfg.chunk_overlap;
        let hop = chunk.saturating_sub(overlap).max(1);
        let spl = self.cfg.samples_per_latent;

        let last = total_frames.saturating_sub(chunk);
        let mut starts = Vec::new();
        let mut s = 0usize;
        while s < last {
            starts.push(s);
            s += hop;
        }
        starts.push(last);

        let max_t = chunk.min(total_frames).max(1);
        let mut chunk_sc = self.alloc_chunk_scratch(max_t)?;
        let mut out = Vec::with_capacity(total_frames * spl * 2);
        let mut pos_samples = 0usize;
        let mut gpu_secs = 0.0f64;
        let mut istft_secs = 0.0f64;
        for &start in &starts {
            let end = (start + chunk).min(total_frames);
            let n_fr = end - start;
            let pcm = self.decode_chunk(&latents[start * d_lat..end * d_lat], n_fr, &mut chunk_sc, &mut gpu_secs, &mut istft_secs)?;
            let stable_end = if start == last { end } else { end - overlap / 2 };
            let keep_start = pos_samples.saturating_sub(start * spl);
            let keep_end = (stable_end - start) * spl;
            if keep_end > keep_start && keep_end * 2 <= pcm.len() {
                out.extend_from_slice(&pcm[keep_start * 2..keep_end * 2]);
            }
            pos_samples = stable_end * spl;
        }
        eprintln!("ace-music-v1-flash Dec: gpu={:.2}s, istft={:.2}s ({} chunks)", gpu_secs, istft_secs, starts.len());
        Ok(out)
    }
}

fn istft_centered_fast(
    spec_chw: &[f32],
    n_frames: usize,
    n_bins_half: usize,
    hop: usize,
    hann: &[f32],
    plan: &FftPlan,
    out_samples: usize,
) -> Vec<f32> {
    let n_fft = plan.n;
    let hw = n_frames * n_bins_half;
    let mut frames_flat = vec![0.0f32; n_frames * n_fft];
    frames_flat
        .par_chunks_mut(n_fft)
        .enumerate()
        .for_each(|(t, re)| {
            let mut im = vec![0.0f32; n_fft];
            let row = t * n_bins_half;
            re[0] = spec_chw[row];
            for k in 1..n_bins_half {
                let r = spec_chw[row + k];
                let ii = spec_chw[hw + row + k];
                re[k] = r;
                im[k] = ii;
                re[n_fft - k] = r;
                im[n_fft - k] = -ii;
            }
            re[n_bins_half] = 0.0;
            plan.ifft_inplace(re, &mut im);
        });

    let total_len = (n_frames.saturating_sub(1)) * hop + n_fft;
    let mut sum = vec![0.0f32; total_len];
    let mut env = vec![0.0f32; total_len];
    for t in 0..n_frames {
        let off = t * hop;
        let fr = &frames_flat[t * n_fft..(t + 1) * n_fft];
        for i in 0..n_fft {
            let w = hann[i];
            sum[off + i] += fr[i] * w;
            env[off + i] += w * w;
        }
    }
    let trim = n_fft / 2;
    let mut out = vec![0.0f32; out_samples];
    for i in 0..out_samples {
        let idx = trim + i;
        if idx < total_len && env[idx] > 1e-12 {
            out[i] = sum[idx] / env[idx];
        }
    }
    out
}

fn fft_radix2_inplace(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let sign = if inverse { 1.0f64 } else { -1.0f64 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = sign * 2.0 * PI / (len as f64);
        let w_re = ang.cos();
        let w_im = ang.sin();
        let mut i = 0usize;
        while i < n {
            let mut cur_re = 1.0f64;
            let mut cur_im = 0.0f64;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * cur_re - im[i + k + half] * cur_im;
                let v_im = re[i + k + half] * cur_im + im[i + k + half] * cur_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                let next_re = cur_re * w_re - cur_im * w_im;
                cur_im = cur_re * w_im + cur_im * w_re;
                cur_re = next_re;
            }
            i += len;
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0 / (n as f64);
        for i in 0..n {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

pub fn istft_centered(
    spec_chw: &[f32],
    n_frames: usize,
    n_bins_half: usize,
    n_fft: usize,
    hop: usize,
    hann: &[f64],
    out_samples: usize,
) -> Vec<f32> {
    let hw = n_frames * n_bins_half;
    let frame_time: Vec<Vec<f64>> = (0..n_frames)
        .into_par_iter()
        .map(|t| {
            let mut re = vec![0.0f64; n_fft];
            let mut im = vec![0.0f64; n_fft];
            let row = t * n_bins_half;
            re[0] = spec_chw[row] as f64;
            im[0] = 0.0;
            for k in 1..n_bins_half {
                let r = spec_chw[row + k] as f64;
                let ii = spec_chw[hw + row + k] as f64;
                re[k] = r;
                im[k] = ii;
                re[n_fft - k] = r;
                im[n_fft - k] = -ii;
            }
            re[n_bins_half] = 0.0;
            im[n_bins_half] = 0.0;
            fft_radix2_inplace(&mut re, &mut im, true);
            re
        })
        .collect();

    let total_len = (n_frames.saturating_sub(1)) * hop + n_fft;
    let mut sum = vec![0.0f64; total_len];
    let mut env = vec![0.0f64; total_len];
    for (t, fr) in frame_time.iter().enumerate() {
        let off = t * hop;
        for i in 0..n_fft {
            let w = hann[i];
            sum[off + i] += fr[i] * w;
            env[off + i] += w * w;
        }
    }
    let trim = n_fft / 2;
    let mut out = vec![0.0f32; out_samples];
    for i in 0..out_samples {
        let idx = trim + i;
        if idx < total_len && env[idx] > 1e-12 {
            out[i] = (sum[idx] / env[idx]) as f32;
        }
    }
    out
}

fn bs1770_k_weight_stereo_gain(samples: &[f32], target_lufs: f32) -> f32 {
    let n_frames = samples.len() / 2;
    if n_frames == 0 {
        return 1.0;
    }
    const B0: [f64; 3] = [1.53512485958697, -2.69169618940638, 1.19839281085285];
    const A0: [f64; 2] = [-1.69065929318241, 0.73248077421585];
    const B1: [f64; 3] = [1.0, -2.0, 1.0];
    const A1: [f64; 2] = [-1.99004745483398, 0.99007225036621];
    let hop = 4800usize;
    let pad_frames = if n_frames < 4 * hop { 4 * hop } else { n_frames };
    let n_hops = pad_frames / hop;
    let mut energies = Vec::with_capacity(n_hops);
    let mut z0 = [[0.0f64; 2]; 2];
    let mut z1 = [[0.0f64; 2]; 2];
    let mut acc = 0.0f64;
    let mut in_hop = 0usize;
    for i in 0..(n_hops * hop) {
        let mut p = 0.0f64;
        for ch in 0..2 {
            let x = if i < n_frames { samples[i * 2 + ch] as f64 } else { 0.0 };
            let y0 = B0[0] * x + z0[ch][0];
            z0[ch][0] = B0[1] * x - A0[0] * y0 + z0[ch][1];
            z0[ch][1] = B0[2] * x - A0[1] * y0;
            let y1 = B1[0] * y0 + z1[ch][0];
            z1[ch][0] = B1[1] * y0 - A1[0] * y1 + z1[ch][1];
            z1[ch][1] = B1[2] * y0 - A1[1] * y1;
            p += y1 * y1;
        }
        acc += p;
        in_hop += 1;
        if in_hop == hop {
            energies.push(acc / (hop as f64));
            acc = 0.0;
            in_hop = 0;
        }
    }
    if energies.len() < 4 {
        return 1.0;
    }
    let abs_gate = 10.0f64.powf((-70.0 + 0.691) / 10.0);
    let mut audible = Vec::with_capacity(energies.len() - 3);
    for w in energies.windows(4) {
        let blk = 0.25 * (w[0] + w[1] + w[2] + w[3]);
        if blk > abs_gate {
            audible.push(blk);
        }
    }
    if audible.is_empty() {
        return 1.0;
    }
    let abs_mean = audible.iter().sum::<f64>() / (audible.len() as f64);
    let rel_gate = abs_mean * 0.1;
    let mut g_sum = 0.0f64;
    let mut g_cnt = 0usize;
    for &b in &audible {
        if b >= rel_gate {
            g_sum += b;
            g_cnt += 1;
        }
    }
    if g_cnt == 0 {
        return 1.0;
    }
    let loudness = -0.691 + 10.0 * (g_sum / (g_cnt as f64)).log10();
    (10.0f64.powf(((target_lufs as f64) - loudness) / 20.0)).clamp(0.1, 8.0) as f32
}

fn build_oversample_4x_fir() -> Vec<f32> {
    let mut fir = Vec::with_capacity(271);
    for k in -135i32..=135i32 {
        let phase = (k as f64) * (0.95 / 4.0);
        let sinc = if phase.abs() < 1e-12 {
            1.0
        } else {
            let x = PI * phase;
            x.sin() / x
        };
        let c = (phase.clamp(-32.0, 32.0) * PI / 64.0).cos();
        fir.push((sinc * c * c * (0.95 / 4.0)) as f32);
    }
    fir
}

fn soft_clip_mono_4x(x: &[f32], fir: &[f32]) -> Vec<f32> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let half = (fir.len() - 1) / 2;
    let up_len = n * 4;
    let mut up = vec![0.0f32; up_len];
    let threshold = 10.0f32.powf(-0.01 / 20.0);
    let knee = 10.0f32.powf(-2.0 / 20.0);
    let room = threshold - knee;
    let mut phases: [Vec<(isize, f32)>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for (ti, &coeff) in fir.iter().enumerate() {
        let offset = (ti as isize) - (half as isize);
        let p = offset.rem_euclid(4) as usize;
        let step = offset.div_euclid(4);
        phases[p].push((step, coeff * 4.0));
    }
    for i in 0..n {
        let base = i * 4;
        for p in 0..4 {
            let mut acc = 0.0f32;
            for &(step, w) in &phases[p] {
                let si = (i as isize) - step;
                if si >= 0 && (si as usize) < n {
                    acc += x[si as usize] * w;
                }
            }
            let a = acc.abs();
            up[base + p] = if a > knee {
                acc.signum() * (threshold - room * (-(a - knee) / room).exp())
            } else {
                acc
            };
        }
    }
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        let center = (i * 4) as isize;
        let mut acc = 0.0f32;
        for (ti, &w) in fir.iter().enumerate() {
            let ui = center + (ti as isize) - (half as isize);
            if ui >= 0 && (ui as usize) < up_len {
                acc += up[ui as usize] * w;
            }
        }
        out[i] = acc.clamp(-1.0, 1.0);
    }
    out
}

pub fn normalize_and_soft_clip_stereo(samples: &mut [f32], target_lufs: f32) {
    let n_frames = samples.len() / 2;
    if n_frames == 0 {
        return;
    }
    let gain = bs1770_k_weight_stereo_gain(samples, target_lufs);
    let mut left = Vec::with_capacity(n_frames);
    let mut right = Vec::with_capacity(n_frames);
    let mut needs_clip = false;
    let knee = 10.0f32.powf(-2.0 / 20.0);
    for i in 0..n_frames {
        let l = samples[i * 2] * gain;
        let r = samples[i * 2 + 1] * gain;
        if l.abs() > knee || r.abs() > knee {
            needs_clip = true;
        }
        left.push(l);
        right.push(r);
    }
    if !needs_clip {
        for i in 0..n_frames {
            samples[i * 2] = left[i].clamp(-1.0, 1.0);
            samples[i * 2 + 1] = right[i].clamp(-1.0, 1.0);
        }
        return;
    }
    let fir = build_oversample_4x_fir();
    let (cl, cr) = rayon::join(|| soft_clip_mono_4x(&left, &fir), || soft_clip_mono_4x(&right, &fir));
    for i in 0..n_frames {
        samples[i * 2] = cl[i];
        samples[i * 2 + 1] = cr[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snake_beta_matches_closed_form() {
        let x = vec![0.5f32, -1.0, 0.25, 2.0];
        let a = vec![2.0f32, 0.5];
        let ib = vec![0.4f32, 1.2];
        let y = snake_beta_1d(&x, 2, 2, &a, &ib);
        for r in 0..2 {
            for c in 0..2 {
                let v = x[r * 2 + c];
                let expected = v + ib[c] * (v * a[c]).sin().powi(2);
                assert!((y[r * 2 + c] - expected).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn phase_upsample_kernel_matches_direct_conv_transpose_1d() {
        let cin = 2usize;
        let cout = 2usize;
        let st = 1usize;
        let sf = 2usize;
        let kt_raw = 3usize;
        let kf_raw = 4usize;
        let mut raw = vec![0.0f32; cout * kt_raw * kf_raw * cin];
        for (i, v) in raw.iter_mut().enumerate() {
            *v = ((i as f32) * 0.17).sin();
        }
        let (k_up, cout_up, kt, kf) = build_phase_upsample_kernel(&raw, cout, kt_raw, kf_raw, cin, st, sf);
        assert_eq!(cout_up, cout * st * sf);
        assert_eq!(kt, 3);
        assert_eq!(kf, 2);

        let tin = 3usize;
        let fin = 4usize;
        let mut x = vec![0.0f32; cin * tin * fin];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) * 0.31 + 0.2).cos();
        }

        let tout = tin * st;
        let fout = fin * sf;
        let mut ref_out = vec![0.0f32; cout * tout * fout];
        for co in 0..cout {
            for ci in 0..cin {
                for ti in 0..tin {
                    for fi in 0..fin {
                        let xv = x[(ci * tin + ti) * fin + fi];
                        for dt in 0..kt_raw {
                            let yo = (ti * st + dt) as isize - 1;
                            if yo < 0 || yo >= tout as isize { continue; }
                            for df in 0..kf_raw {
                                let xo = (fi * sf + df) as isize - 1;
                                if xo < 0 || xo >= fout as isize { continue; }
                                let w = raw[((co * kt_raw + dt) * kf_raw + df) * cin + ci];
                                ref_out[(co * tout + yo as usize) * fout + xo as usize] += xv * w;
                            }
                        }
                    }
                }
            }
        }

        let t_up = tin;
        let f_up = fin + 1;
        let mut conv_out = vec![0.0f32; cout_up * t_up * f_up];
        for r in 0..cout_up {
            for ti in 0..t_up {
                for fi in 0..f_up {
                    let mut acc = 0.0f32;
                    for ci in 0..cin {
                        for dt in 0..kt {
                            let sy = (ti + dt) as isize - 1;
                            if sy < 0 || sy >= tin as isize { continue; }
                            for df in 0..kf {
                                let sx = (fi + df) as isize - 1;
                                if sx < 0 || sx >= fin as isize { continue; }
                                let w = k_up[(((r * cin + ci) * kt + dt) * kf) + df];
                                acc += x[(ci * tin + sy as usize) * fin + sx as usize] * w;
                            }
                        }
                    }
                    conv_out[(r * t_up + ti) * f_up + fi] = acc;
                }
            }
        }
        let off_f = sf / 2;
        for co in 0..cout {
            for yo in 0..tout {
                for xo in 0..fout {
                    let xf_full = xo + off_f;
                    let fi = xf_full / sf;
                    let slot_f = xf_full % sf;
                    let r = co * sf + slot_f;
                    let got = conv_out[(r * t_up + yo) * f_up + fi];
                    let exp = ref_out[(co * tout + yo) * fout + xo];
                    assert!((got - exp).abs() < 1e-4, "mismatch at ({co},{yo},{xo}): got={got} exp={exp}");
                }
            }
        }
    }

    #[test]
    fn istft_centered_reconstructs_sine_wave() {
        let n_fft = 256usize;
        let hop = 64usize;
        let hann: Vec<f64> = (0..n_fft)
            .map(|i| 0.5 - 0.5 * (2.0 * PI * (i as f64) / (n_fft as f64)).cos())
            .collect();
        let n_frames = 16usize;
        let out_samples = n_frames * hop;
        let mut sig = vec![0.0f64; out_samples + n_fft];
        for i in 0..sig.len() {
            sig[i] = (2.0 * PI * 7.0 * (i as f64) / (n_fft as f64)).sin();
        }
        let n_half = n_fft / 2;
        let mut spec = vec![0.0f32; 2 * n_frames * n_half];
        for t in 0..n_frames {
            let mut re = vec![0.0f64; n_fft];
            let mut im = vec![0.0f64; n_fft];
            for i in 0..n_fft {
                re[i] = sig[t * hop + i] * hann[i];
            }
            fft_radix2_inplace(&mut re, &mut im, false);
            for k in 0..n_half {
                spec[t * n_half + k] = re[k] as f32;
                spec[n_frames * n_half + t * n_half + k] = im[k] as f32;
            }
        }
        let recon = istft_centered(&spec, n_frames, n_half, n_fft, hop, &hann, out_samples);
        let trim = n_fft / 2;
        let mut max_err = 0.0f64;
        for i in hop..(out_samples - hop) {
            let err = (recon[i] as f64 - sig[trim + i]).abs();
            if err > max_err { max_err = err; }
        }
        assert!(max_err < 1e-4, "istft reconstruction error too high: {max_err}");
    }

    #[test]
    fn bs1770_and_oversampled_soft_clip_bounds() {
        let n = 24000usize;
        let mut stereo = vec![0.0f32; n * 2];
        for i in 0..n {
            let v = (2.0 * PI * 1000.0 * (i as f64) / 48000.0).sin() as f32 * 0.2;
            stereo[i * 2] = v;
            stereo[i * 2 + 1] = v;
        }
        let g = bs1770_k_weight_stereo_gain(&stereo, -16.0);
        assert!(g > 0.5 && g < 2.0, "unexpected BS.1770 gain: {g}");
        normalize_and_soft_clip_stereo(&mut stereo, -16.0);
        for &s in &stereo {
            assert!(s.is_finite() && s.abs() <= 1.0);
        }
        let mut hot = vec![0.0f32; 4096 * 2];
        for i in 0..4096 {
            let v = (2.0 * PI * 440.0 * (i as f64) / 48000.0).sin() as f32 * 2.5;
            hot[i * 2] = v;
            hot[i * 2 + 1] = v;
        }
        let fir = build_oversample_4x_fir();
        let clipped = soft_clip_mono_4x(&hot.iter().step_by(2).copied().collect::<Vec<_>>(), &fir);
        assert_eq!(clipped.len(), 4096);
        assert!(clipped.iter().all(|&v| v.is_finite() && v.abs() <= 1.0));
    }
}
