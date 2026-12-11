use anyhow::Result;
use rad_core::arch::ops_ext;
use rad_core::ops;
use rad_core::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, upload_f32, GpuLinear, LinearFormat, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::path::Path;

pub struct Wan22Config {
    pub num_layers: usize,
    pub dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub text_dim: usize,
    pub freq_dim: usize,
    pub patch_size: [usize; 3],
    pub eps: f32,
    pub rope_theta: f32,
    pub shift: f32,
    pub default_steps: usize,
    pub default_guidance: f32,
}

impl Default for Wan22Config {
    fn default() -> Self {
        Self {
            num_layers: 30,
            dim: 3072,
            num_heads: 24,
            head_dim: 128,
            ffn_dim: 14336,
            in_dim: 48,
            out_dim: 48,
            text_dim: 4096,
            freq_dim: 256,
            patch_size: [1, 2, 2],
            eps: 1e-6,
            rope_theta: 10000.0,
            shift: 5.0,
            default_steps: 50,
            default_guidance: 5.0,
        }
    }
}

struct Wan22Block {
    modulation: DevBuf,
    norm3_mod: DevBuf,
    sa_q: GpuLinear,
    sa_k: GpuLinear,
    sa_v: GpuLinear,
    sa_o: GpuLinear,
    sa_qn: DevBuf,
    sa_kn: DevBuf,
    ca_q: GpuLinear,
    ca_k: GpuLinear,
    ca_v: GpuLinear,
    ca_o: GpuLinear,
    ca_qn: DevBuf,
    ca_kn: DevBuf,
    ffn_in: GpuLinear,
    ffn_out: GpuLinear,
}

pub struct Wan22DiT {
    pub cfg: Wan22Config,
    patch_emb: GpuLinear,
    time_in1: GpuLinear,
    time_in2: GpuLinear,
    time_proj: GpuLinear,
    txt_in1: GpuLinear,
    txt_in2: GpuLinear,
    blocks: Vec<Wan22Block>,
    head_mod: DevBuf,
    #[allow(dead_code)]
    head_norm: DevBuf,
    head_proj: GpuLinear,
    stream: HipStream,
    buf_tsin: DevBuf,
    buf_th: DevBuf,
    buf_temb: DevBuf,
    buf_tmod6: DevBuf,
    buf_bmod6: DevBuf,
    buf_hmod2: DevBuf,
    scratch_cap: usize,
    buf_x: DevBuf,
    buf_norm: DevBuf,
    buf_q: DevBuf,
    buf_k: DevBuf,
    buf_v: DevBuf,
    buf_attn: DevBuf,
    buf_ff: DevBuf,
    buf_xq: DevBuf,
    buf_txt_proj: DevBuf,
    txt_cap: usize,
    txt_kv_cache: Vec<(DevBuf, DevBuf)>,
    txt_cache_key: Option<(usize, usize)>,
}

fn sinusoidal_embed(val: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0.0f32; dim];
    for i in 0..half {
        let freq = (-10000.0f32.ln() * (i as f32) / (half as f32)).exp();
        let a = val * freq;
        out[i] = a.cos();
        out[half + i] = a.sin();
    }
    out
}

pub fn build_wan_3d_rope(f_lat: usize, h_p: usize, w_p: usize, head_dim: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let dh = head_dim / 6;
    let dw = head_dim / 6;
    let dt = half - dh - dw;
    let n = f_lat * h_p * w_p;
    let mut cos_t = vec![1.0f32; n * head_dim];
    let mut sin_t = vec![0.0f32; n * head_dim];
    let freqs_t: Vec<f64> = (0..dt).map(|i| 1.0 / (theta as f64).powf((i as f64) / (dt.max(1) as f64))).collect();
    let freqs_h: Vec<f64> = (0..dh).map(|i| 1.0 / (theta as f64).powf((i as f64) / (dh.max(1) as f64))).collect();
    let freqs_w: Vec<f64> = (0..dw).map(|i| 1.0 / (theta as f64).powf((i as f64) / (dw.max(1) as f64))).collect();
    let mut idx = 0usize;
    for ft in 0..f_lat {
        for py in 0..h_p {
            for px in 0..w_p {
                let base = idx * head_dim;
                for (i, &f) in freqs_t.iter().enumerate() {
                    let a = (ft as f64) * f;
                    let c = a.cos() as f32;
                    let s = a.sin() as f32;
                    cos_t[base + 2 * i] = c;
                    cos_t[base + 2 * i + 1] = c;
                    sin_t[base + 2 * i] = s;
                    sin_t[base + 2 * i + 1] = s;
                }
                for (i, &f) in freqs_h.iter().enumerate() {
                    let a = (py as f64) * f;
                    let c = a.cos() as f32;
                    let s = a.sin() as f32;
                    let o = base + 2 * (dt + i);
                    cos_t[o] = c;
                    cos_t[o + 1] = c;
                    sin_t[o] = s;
                    sin_t[o + 1] = s;
                }
                for (i, &f) in freqs_w.iter().enumerate() {
                    let a = (px as f64) * f;
                    let c = a.cos() as f32;
                    let s = a.sin() as f32;
                    let o = base + 2 * (dt + dh + i);
                    cos_t[o] = c;
                    cos_t[o + 1] = c;
                    sin_t[o] = s;
                    sin_t[o + 1] = s;
                }
                idx += 1;
            }
        }
    }
    (cos_t, sin_t)
}

pub fn unpatchify_wan_3d(
    patches: &[f32],
    c: usize,
    f_lat: usize,
    h_lat: usize,
    w_lat: usize,
    pt: usize,
    ph: usize,
    pw: usize,
) -> Vec<f32> {
    let f_p = f_lat / pt;
    let h_p = h_lat / ph;
    let w_p = w_lat / pw;
    let pdim = pt * ph * pw * c;
    let mut out = vec![0.0f32; c * f_lat * h_lat * w_lat];
    let hw = h_lat * w_lat;
    for fp in 0..f_p {
        for hp in 0..h_p {
            for wp in 0..w_p {
                let tok = (fp * h_p + hp) * w_p + wp;
                let base = tok * pdim;
                for dt in 0..pt {
                    let ft = fp * pt + dt;
                    for dy in 0..ph {
                        let y = hp * ph + dy;
                        for dx in 0..pw {
                            let x = wp * pw + dx;
                            let p_off = base + ((dt * ph + dy) * pw + dx) * c;
                            for ch in 0..c {
                                out[(ch * f_lat + ft) * hw + y * w_lat + x] = patches[p_off + ch];
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

fn load_layernorm_mod(src: &WeightSource, w_cands: &[&str], b_cands: &[&str], dim: usize) -> Result<DevBuf> {
    let mut w = vec![1.0f32; dim];
    for c in w_cands {
        if src.has_tensor(c) {
            w = src.load_f32(c)?;
            break;
        }
    }
    let mut b = vec![0.0f32; dim];
    for c in b_cands {
        if src.has_tensor(c) {
            b = src.load_f32(c)?;
            break;
        }
    }
    let mut packed = vec![0.0f32; 2 * dim];
    for i in 0..dim {
        packed[i] = b.get(i).copied().unwrap_or(0.0);
        packed[dim + i] = w.get(i).copied().unwrap_or(1.0) - 1.0;
    }
    upload_f32(&packed)
}

impl Wan22DiT {
    pub fn load(path: &Path, prefer_q4: bool, lora_spec: Option<&str>) -> Result<Self> {
        #[cfg(target_os = "macos")]
        if std::env::var_os("RAD_FLUX_I8").is_none() {
            std::env::set_var("RAD_FLUX_I8", "0");
        }
        let src = WeightSource::open_with_lora_spec(path, lora_spec)?;
        let fmt = if prefer_q4 { LinearFormat::Q4_0 } else { LinearFormat::Q8_0 };
        let mut cfg = Wan22Config::default();
        let pfx = if src.has_tensor("model.diffusion_model.blocks.0.self_attn.q.weight") {
            "model.diffusion_model."
        } else if src.has_tensor("diffusion_model.blocks.0.self_attn.q.weight") {
            "diffusion_model."
        } else {
            ""
        };
        let is_diffusers = src.has_tensor(&format!("{pfx}blocks.0.attn1.to_q.weight"));
        let pe_w = format!("{pfx}patch_embedding.weight");
        let pe_b = format!("{pfx}patch_embedding.bias");
        if let Ok(sh) = src.tensor_shape(&pe_w) {
            cfg.dim = sh[0];
            if sh.len() == 5 {
                cfg.in_dim = sh[1];
                cfg.out_dim = sh[1];
                cfg.patch_size = [sh[2], sh[3], sh[4]];
            } else if sh.len() == 2 {
                cfg.in_dim = (sh[1] / 4).max(1);
                cfg.out_dim = cfg.in_dim;
            }
            cfg.num_heads = (cfg.dim / 128).max(1);
            cfg.head_dim = cfg.dim / cfg.num_heads;
        }
        let mut nl = 0usize;
        while src.has_tensor(&format!("{pfx}blocks.{nl}.self_attn.q.weight"))
            || src.has_tensor(&format!("{pfx}blocks.{nl}.attn1.to_q.weight"))
        {
            nl += 1;
        }
        cfg.num_layers = nl.max(1);
        if let Ok(sh) = src.tensor_shape(&format!("{pfx}blocks.0.ffn.0.weight"))
            .or_else(|_| src.tensor_shape(&format!("{pfx}blocks.0.ffn.net.0.proj.weight")))
        {
            if sh.len() >= 2 {
                cfg.ffn_dim = sh[0];
            }
        }
        let path_low = path.to_string_lossy().to_ascii_lowercase();
        let lora_low = lora_spec.unwrap_or("").to_ascii_lowercase();
        if lora_low.contains("4step") || lora_low.contains("lightx2v") {
            cfg.default_steps = 4;
            cfg.default_guidance = 1.0;
        } else if path_low.contains("turbo") || path_low.contains("fast") || path_low.contains("lightning") {
            cfg.default_steps = 8;
            cfg.default_guidance = 1.0;
        }
        let p_prod = (cfg.patch_size[0] * cfg.patch_size[1] * cfg.patch_size[2]).max(1);
        if let Ok(sh) = src.tensor_shape(&format!("{pfx}head.head.weight"))
            .or_else(|_| src.tensor_shape(&format!("{pfx}proj_out.weight")))
        {
            if let Some(&rows) = sh.first() {
                if rows >= p_prod && rows % p_prod == 0 {
                    cfg.out_dim = rows / p_prod;
                }
            }
        }
        let dim = cfg.dim;
        let patch_emb = src.load_linear_gpu(&pe_w, if src.has_tensor(&pe_b) { Some(pe_b.as_str()) } else { None }, LinearFormat::F32)?;
        let time_in1 = src.load_linear_first_of(
            &[&format!("{pfx}time_embedding.0.weight"), &format!("{pfx}condition_embedder.time_embedder.linear_1.weight")],
            &[&format!("{pfx}time_embedding.0.bias"), &format!("{pfx}condition_embedder.time_embedder.linear_1.bias")],
            LinearFormat::F32,
        )?;
        let time_in2 = src.load_linear_first_of(
            &[&format!("{pfx}time_embedding.2.weight"), &format!("{pfx}condition_embedder.time_embedder.linear_2.weight")],
            &[&format!("{pfx}time_embedding.2.bias"), &format!("{pfx}condition_embedder.time_embedder.linear_2.bias")],
            LinearFormat::F32,
        )?;
        let time_proj = src.load_linear_first_of(
            &[&format!("{pfx}time_projection.1.weight"), &format!("{pfx}condition_embedder.time_proj.weight")],
            &[&format!("{pfx}time_projection.1.bias"), &format!("{pfx}condition_embedder.time_proj.bias")],
            LinearFormat::F32,
        )?;
        let txt_in1 = src.load_linear_first_of(
            &[&format!("{pfx}text_embedding.0.weight"), &format!("{pfx}condition_embedder.text_embedder.linear_1.weight")],
            &[&format!("{pfx}text_embedding.0.bias"), &format!("{pfx}condition_embedder.text_embedder.linear_1.bias")],
            fmt,
        )?;
        let txt_in2 = src.load_linear_first_of(
            &[&format!("{pfx}text_embedding.2.weight"), &format!("{pfx}condition_embedder.text_embedder.linear_2.weight")],
            &[&format!("{pfx}text_embedding.2.bias"), &format!("{pfx}condition_embedder.text_embedder.linear_2.bias")],
            fmt,
        )?;
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let bp = format!("{pfx}blocks.{i}");
            let modulation = if src.has_tensor(&format!("{bp}.modulation")) {
                src.load_f32_dev(&format!("{bp}.modulation"))?
            } else {
                src.load_f32_dev(&format!("{bp}.scale_shift_table"))?
            };
            let norm3_mod = if is_diffusers {
                load_layernorm_mod(&src, &[&format!("{bp}.norm2.weight")], &[&format!("{bp}.norm2.bias")], dim)?
            } else {
                load_layernorm_mod(&src, &[&format!("{bp}.norm3.weight")], &[&format!("{bp}.norm3.bias")], dim)?
            };
            let blk = if is_diffusers {
                Wan22Block {
                    modulation,
                    norm3_mod,
                    sa_q: src.load_linear_gpu(&format!("{bp}.attn1.to_q.weight"), Some(&format!("{bp}.attn1.to_q.bias")), fmt)?,
                    sa_k: src.load_linear_gpu(&format!("{bp}.attn1.to_k.weight"), Some(&format!("{bp}.attn1.to_k.bias")), fmt)?,
                    sa_v: src.load_linear_gpu(&format!("{bp}.attn1.to_v.weight"), Some(&format!("{bp}.attn1.to_v.bias")), fmt)?,
                    sa_o: src.load_linear_gpu(&format!("{bp}.attn1.to_out.0.weight"), Some(&format!("{bp}.attn1.to_out.0.bias")), fmt)?,
                    sa_qn: src.load_f32_dev(&format!("{bp}.attn1.norm_q.weight"))?,
                    sa_kn: src.load_f32_dev(&format!("{bp}.attn1.norm_k.weight"))?,
                    ca_q: src.load_linear_gpu(&format!("{bp}.attn2.to_q.weight"), Some(&format!("{bp}.attn2.to_q.bias")), fmt)?,
                    ca_k: src.load_linear_gpu(&format!("{bp}.attn2.to_k.weight"), Some(&format!("{bp}.attn2.to_k.bias")), fmt)?,
                    ca_v: src.load_linear_gpu(&format!("{bp}.attn2.to_v.weight"), Some(&format!("{bp}.attn2.to_v.bias")), fmt)?,
                    ca_o: src.load_linear_gpu(&format!("{bp}.attn2.to_out.0.weight"), Some(&format!("{bp}.attn2.to_out.0.bias")), fmt)?,
                    ca_qn: src.load_f32_dev(&format!("{bp}.attn2.norm_q.weight"))?,
                    ca_kn: src.load_f32_dev(&format!("{bp}.attn2.norm_k.weight"))?,
                    ffn_in: src.load_linear_gpu(&format!("{bp}.ffn.net.0.proj.weight"), Some(&format!("{bp}.ffn.net.0.proj.bias")), fmt)?,
                    ffn_out: src.load_linear_gpu(&format!("{bp}.ffn.net.2.weight"), Some(&format!("{bp}.ffn.net.2.bias")), fmt)?,
                }
            } else {
                Wan22Block {
                    modulation,
                    norm3_mod,
                    sa_q: src.load_linear_gpu(&format!("{bp}.self_attn.q.weight"), Some(&format!("{bp}.self_attn.q.bias")), fmt)?,
                    sa_k: src.load_linear_gpu(&format!("{bp}.self_attn.k.weight"), Some(&format!("{bp}.self_attn.k.bias")), fmt)?,
                    sa_v: src.load_linear_gpu(&format!("{bp}.self_attn.v.weight"), Some(&format!("{bp}.self_attn.v.bias")), fmt)?,
                    sa_o: src.load_linear_gpu(&format!("{bp}.self_attn.o.weight"), Some(&format!("{bp}.self_attn.o.bias")), fmt)?,
                    sa_qn: src.load_f32_dev(&format!("{bp}.self_attn.norm_q.weight"))?,
                    sa_kn: src.load_f32_dev(&format!("{bp}.self_attn.norm_k.weight"))?,
                    ca_q: src.load_linear_gpu(&format!("{bp}.cross_attn.q.weight"), Some(&format!("{bp}.cross_attn.q.bias")), fmt)?,
                    ca_k: src.load_linear_gpu(&format!("{bp}.cross_attn.k.weight"), Some(&format!("{bp}.cross_attn.k.bias")), fmt)?,
                    ca_v: src.load_linear_gpu(&format!("{bp}.cross_attn.v.weight"), Some(&format!("{bp}.cross_attn.v.bias")), fmt)?,
                    ca_o: src.load_linear_gpu(&format!("{bp}.cross_attn.o.weight"), Some(&format!("{bp}.cross_attn.o.bias")), fmt)?,
                    ca_qn: src.load_f32_dev(&format!("{bp}.cross_attn.norm_q.weight"))?,
                    ca_kn: src.load_f32_dev(&format!("{bp}.cross_attn.norm_k.weight"))?,
                    ffn_in: src.load_linear_gpu(&format!("{bp}.ffn.0.weight"), Some(&format!("{bp}.ffn.0.bias")), fmt)?,
                    ffn_out: src.load_linear_gpu(&format!("{bp}.ffn.2.weight"), Some(&format!("{bp}.ffn.2.bias")), fmt)?,
                }
            };
            blocks.push(blk);
        }
        let head_mod = if src.has_tensor(&format!("{pfx}head.modulation")) {
            src.load_f32_dev(&format!("{pfx}head.modulation"))?
        } else {
            src.load_f32_dev(&format!("{pfx}scale_shift_table"))?
        };
        let head_norm = upload_f32(&vec![1.0f32; dim])?;
        let head_proj = src.load_linear_first_of(
            &[&format!("{pfx}head.head.weight"), &format!("{pfx}proj_out.weight")],
            &[&format!("{pfx}head.head.bias"), &format!("{pfx}proj_out.bias")],
            LinearFormat::F32,
        )?;
        let mut stream: HipStream = std::ptr::null_mut();
        unsafe {
            let rc = rad_hip::hipStreamCreate(&mut stream);
            if rc != rad_hip::HIP_SUCCESS {
                anyhow::bail!("hipStreamCreate failed rc={rc}");
            }
        }
        Ok(Self {
            cfg,
            patch_emb,
            time_in1,
            time_in2,
            time_proj,
            txt_in1,
            txt_in2,
            blocks,
            head_mod,
            head_norm,
            head_proj,
            stream,
            buf_tsin: dev_alloc(256 * 4)?,
            buf_th: dev_alloc(dim * 4)?,
            buf_temb: dev_alloc(dim * 4)?,
            buf_tmod6: dev_alloc(6 * dim * 4)?,
            buf_bmod6: dev_alloc(6 * dim * 4)?,
            buf_hmod2: dev_alloc(2 * dim * 4)?,
            scratch_cap: 0,
            buf_x: dev_alloc(16)?,
            buf_norm: dev_alloc(16)?,
            buf_q: dev_alloc(16)?,
            buf_k: dev_alloc(16)?,
            buf_v: dev_alloc(16)?,
            buf_attn: dev_alloc(16)?,
            buf_ff: dev_alloc(16)?,
            buf_xq: dev_alloc(16)?,
            buf_txt_proj: dev_alloc(16)?,
            txt_cap: 0,
            txt_kv_cache: Vec::new(),
            txt_cache_key: None,
        })
    }

    pub fn stream(&self) -> HipStream {
        self.stream
    }

    pub fn reset_txt_cache(&mut self) {
        self.txt_cache_key = None;
    }

    fn ensure_scratch(&mut self, seq_len: usize) -> Result<()> {
        if seq_len <= self.scratch_cap {
            return Ok(());
        }
        let dim = self.cfg.dim;
        let ffn = self.cfg.ffn_dim;
        let max_k = dim.max(ffn).max(self.cfg.text_dim);
        self.buf_x = dev_alloc(seq_len * dim * 4)?;
        self.buf_norm = dev_alloc(seq_len * dim * 4)?;
        self.buf_q = dev_alloc(seq_len * dim * 4)?;
        self.buf_k = dev_alloc(seq_len * dim * 4)?;
        self.buf_v = dev_alloc(seq_len * dim * 4)?;
        self.buf_attn = dev_alloc(seq_len * dim * 4)?;
        self.buf_ff = dev_alloc(seq_len * ffn * 4)?;
        self.buf_xq = dev_alloc(seq_len * (max_k / 32) * 40 + 64)?;
        self.scratch_cap = seq_len;
        Ok(())
    }

    fn prepare_txt_kv(&mut self, d_txt: &DevBuf, txt_len: usize) -> Result<()> {
        let dim = self.cfg.dim;
        let s = self.stream;
        if txt_len > self.txt_cap {
            self.buf_txt_proj = dev_alloc(txt_len * dim * 4)?;
            self.txt_cap = txt_len;
        }
        let d_h = dev_alloc(txt_len * dim * 4)?;
        self.txt_in1.matmul(s, d_txt.ptr as *const f32, self.buf_xq.ptr, d_h.ptr as *mut f32, txt_len)?;
        unsafe {
            ops_ext::rad_flux_vec_op(s, d_h.ptr as *const f32, std::ptr::null(), d_h.ptr as *mut f32, (txt_len * dim) as i32, 1);
        }
        self.txt_in2.matmul(s, d_h.ptr as *const f32, self.buf_xq.ptr, self.buf_txt_proj.ptr as *mut f32, txt_len)?;
        self.txt_kv_cache.clear();
        for blk in &self.blocks {
            let ck = dev_alloc(txt_len * dim * 4)?;
            let cv = dev_alloc(txt_len * dim * 4)?;
            blk.ca_k.matmul(s, self.buf_txt_proj.ptr as *const f32, self.buf_xq.ptr, ck.ptr as *mut f32, txt_len)?;
            blk.ca_v.matmul(s, self.buf_txt_proj.ptr as *const f32, self.buf_xq.ptr, cv.ptr as *mut f32, txt_len)?;
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, ck.ptr as *const f32, blk.ca_kn.ptr as *const f32, ck.ptr as *mut f32, dim as i32, txt_len as i32, self.cfg.eps, 0.0);
            }
            self.txt_kv_cache.push((ck, cv));
        }
        Ok(())
    }

    pub fn forward_step(
        &mut self,
        d_patches: &DevBuf,
        seq_len: usize,
        d_txt: &DevBuf,
        txt_len: usize,
        sigma: f32,
        d_cos: &DevBuf,
        d_sin: &DevBuf,
        d_out: &mut DevBuf,
    ) -> Result<()> {
        let dim = self.cfg.dim;
        let ffn = self.cfg.ffn_dim;
        let nh = self.cfg.num_heads;
        let dh = self.cfg.head_dim;
        let eps = self.cfg.eps;
        self.ensure_scratch(seq_len.max(txt_len))?;
        let key = (d_txt.ptr as usize, txt_len);
        if self.txt_cache_key != Some(key) {
            self.prepare_txt_kv(d_txt, txt_len)?;
            self.txt_cache_key = Some(key);
        }
        let s = self.stream;
        let tsin = sinusoidal_embed(sigma * 1000.0, self.cfg.freq_dim);
        dev_copy_from(&mut self.buf_tsin, unsafe { std::slice::from_raw_parts(tsin.as_ptr() as *const u8, tsin.len() * 4) }, Some(s))?;
        self.time_in1.matmul(s, self.buf_tsin.ptr as *const f32, self.buf_xq.ptr, self.buf_th.ptr as *mut f32, 1)?;
        unsafe {
            ops_ext::rad_flux_silu(s, self.buf_th.ptr as *const f32, self.buf_th.ptr as *mut f32, dim as i32);
        }
        self.time_in2.matmul(s, self.buf_th.ptr as *const f32, self.buf_xq.ptr, self.buf_temb.ptr as *mut f32, 1)?;
        unsafe {
            ops_ext::rad_flux_silu(s, self.buf_temb.ptr as *const f32, self.buf_th.ptr as *mut f32, dim as i32);
        }
        self.time_proj.matmul(s, self.buf_th.ptr as *const f32, self.buf_xq.ptr, self.buf_tmod6.ptr as *mut f32, 1)?;
        self.patch_emb.matmul(s, d_patches.ptr as *const f32, self.buf_xq.ptr, self.buf_x.ptr as *mut f32, seq_len)?;

        let x_ptr = self.buf_x.ptr as *mut f32;
        let norm_ptr = self.buf_norm.ptr as *mut f32;
        let q_ptr = self.buf_q.ptr as *mut f32;
        let k_ptr = self.buf_k.ptr as *mut f32;
        let v_ptr = self.buf_v.ptr as *mut f32;
        let attn_ptr = self.buf_attn.ptr as *mut f32;
        let ff_ptr = self.buf_ff.ptr as *mut f32;
        let bmod = self.buf_bmod6.ptr as *mut f32;

        for (li, blk) in self.blocks.iter().enumerate() {
            unsafe {
                ops::rad_vec_add(s, self.buf_tmod6.ptr as *const f32, blk.modulation.ptr as *const f32, bmod, (6 * dim) as i32);
                let mod1 = bmod as *const f32;
                let gate1 = bmod.add(2 * dim) as *const f32;
                let mod2 = bmod.add(3 * dim) as *const f32;
                let gate2 = bmod.add(5 * dim) as *const f32;

                ops_ext::rad_flux_adaln_mod_q8(s, x_ptr, mod1, norm_ptr, std::ptr::null_mut(), dim as i32, seq_len as i32, eps, 0, 0);
                ops::rad_quantize_q8_1(s, norm_ptr, self.buf_xq.ptr, dim as i32, seq_len as i32);
                blk.sa_q.matmul_prequant(s, self.buf_xq.ptr, norm_ptr, q_ptr, seq_len)?;
                blk.sa_k.matmul_prequant(s, self.buf_xq.ptr, norm_ptr, k_ptr, seq_len)?;
                blk.sa_v.matmul_prequant(s, self.buf_xq.ptr, norm_ptr, v_ptr, seq_len)?;
                ops_ext::rad_llm_rmsnorm(s, q_ptr, blk.sa_qn.ptr as *const f32, q_ptr, dim as i32, seq_len as i32, eps, 0.0);
                ops_ext::rad_llm_rmsnorm(s, k_ptr, blk.sa_kn.ptr as *const f32, k_ptr, dim as i32, seq_len as i32, eps, 0.0);
                ops_ext::rad_flux_qk_norm_rope(s, q_ptr, k_ptr, std::ptr::null(), std::ptr::null(), d_cos.ptr as *const f32, d_sin.ptr as *const f32, seq_len as i32, nh as i32, dh as i32, 0.0);
                ops_ext::rad_flux_bidir_attn(s, q_ptr, k_ptr, v_ptr, attn_ptr, seq_len as i32, nh as i32, dh as i32);
                blk.sa_o.matmul(s, attn_ptr, self.buf_xq.ptr, norm_ptr, seq_len)?;
                ops_ext::rad_flux_gated_res_add(s, x_ptr, norm_ptr, std::ptr::null(), gate1, dim as i32, seq_len as i32);

                ops_ext::rad_flux_adaln_mod_q8(s, x_ptr, blk.norm3_mod.ptr as *const f32, norm_ptr, std::ptr::null_mut(), dim as i32, seq_len as i32, eps, 0, 0);
                blk.ca_q.matmul(s, norm_ptr, self.buf_xq.ptr, q_ptr, seq_len)?;
                ops_ext::rad_llm_rmsnorm(s, q_ptr, blk.ca_qn.ptr as *const f32, q_ptr, dim as i32, seq_len as i32, eps, 0.0);
                let (ref ck, ref cv) = self.txt_kv_cache[li];
                ops_ext::rad_flux_cross_attn(s, q_ptr, ck.ptr as *const f32, cv.ptr as *const f32, attn_ptr, seq_len as i32, txt_len as i32, nh as i32, dh as i32, 0);
                blk.ca_o.matmul(s, attn_ptr, self.buf_xq.ptr, norm_ptr, seq_len)?;
                ops::rad_vec_add(s, x_ptr, norm_ptr, x_ptr, (seq_len * dim) as i32);

                ops_ext::rad_flux_adaln_mod_q8(s, x_ptr, mod2, norm_ptr, std::ptr::null_mut(), dim as i32, seq_len as i32, eps, 0, 0);
                blk.ffn_in.matmul(s, norm_ptr, self.buf_xq.ptr, ff_ptr, seq_len)?;
                ops_ext::rad_flux_vec_op(s, ff_ptr, std::ptr::null(), ff_ptr, (seq_len * ffn) as i32, 1);
                blk.ffn_out.matmul(s, ff_ptr, self.buf_xq.ptr, norm_ptr, seq_len)?;
                ops_ext::rad_flux_gated_res_add(s, x_ptr, norm_ptr, std::ptr::null(), gate2, dim as i32, seq_len as i32);
            }
        }
        let hmod = self.buf_hmod2.ptr as *mut f32;
        unsafe {
            ops::rad_vec_add(s, self.buf_temb.ptr as *const f32, self.head_mod.ptr as *const f32, hmod, dim as i32);
            ops::rad_vec_add(s, self.buf_temb.ptr as *const f32, (self.head_mod.ptr as *const f32).add(dim), hmod.add(dim), dim as i32);
            ops_ext::rad_flux_adaln_mod_q8(s, x_ptr, hmod as *const f32, norm_ptr, std::ptr::null_mut(), dim as i32, seq_len as i32, eps, 0, 0);
        }
        self.head_proj.matmul(s, norm_ptr, self.buf_xq.ptr, d_out.ptr as *mut f32, seq_len)?;
        Ok(())
    }

    pub fn denoise_latents(
        &mut self,
        init_latents: &[f32],
        first_frame_lat: Option<&[f32]>,
        f_lat: usize,
        h_lat: usize,
        w_lat: usize,
        txt_emb: &[f32],
        uncond_emb: Option<&[f32]>,
        txt_len: usize,
        sigmas: &[f32],
        guidance: f32,
    ) -> Result<Vec<f32>> {
        self.denoise_latents_moe(
            None,
            init_latents,
            first_frame_lat,
            None,
            f_lat,
            h_lat,
            w_lat,
            txt_emb,
            uncond_emb,
            txt_len,
            sigmas,
            guidance,
            0.875,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn denoise_latents_moe(
        &mut self,
        mut low_dit: Option<&mut Wan22DiT>,
        init_latents: &[f32],
        first_frame_lat: Option<&[f32]>,
        i2v_cond: Option<&[f32]>,
        f_lat: usize,
        h_lat: usize,
        w_lat: usize,
        txt_emb: &[f32],
        uncond_emb: Option<&[f32]>,
        txt_len: usize,
        sigmas: &[f32],
        guidance: f32,
        boundary_ratio: f32,
    ) -> Result<Vec<f32>> {
        let c_in = self.cfg.in_dim;
        let c_out = self.cfg.out_dim;
        let is_i2v_concat = c_in == c_out * 2 + 4;
        let pt = self.cfg.patch_size[0];
        let ph = self.cfg.patch_size[1];
        let pw = self.cfg.patch_size[2];
        let h_p = h_lat / ph;
        let w_p = w_lat / pw;
        let seq_len = (f_lat / pt) * h_p * w_p;
        let in_patch_dim = c_in * pt * ph * pw;
        let out_patch_dim = c_out * pt * ph * pw;

        let (cos_h, sin_h) = build_wan_3d_rope(f_lat / pt, h_p, w_p, self.cfg.head_dim, self.cfg.rope_theta);
        let d_cos = upload_f32(&cos_h)?;
        let d_sin = upload_f32(&sin_h)?;
        let d_txt = upload_f32(txt_emb)?;
        let d_uncond = match uncond_emb {
            Some(u) => Some(upload_f32(u)?),
            None => None,
        };
        self.reset_txt_cache();
        if let Some(ref mut ld) = low_dit {
            ld.reset_txt_cache();
        }
        let mut lat = init_latents.to_vec();
        let hw = h_lat * w_lat;
        if !is_i2v_concat {
            if let Some(ff) = first_frame_lat {
                for ch in 0..c_out {
                    lat[(ch * f_lat) * hw..(ch * f_lat + 1) * hw].copy_from_slice(&ff[ch * hw..(ch + 1) * hw]);
                }
            }
        }
        let mut d_in = dev_alloc(seq_len * in_patch_dim * 4)?;
        let mut d_out_c = dev_alloc(seq_len * out_patch_dim * 4)?;
        let mut d_out_u = dev_alloc(seq_len * out_patch_dim * 4)?;
        let mut out_c_h = vec![0.0f32; seq_len * out_patch_dim];
        let mut out_u_h = vec![0.0f32; seq_len * out_patch_dim];
        let steps = sigmas.len().saturating_sub(1);
        let use_split_step = low_dit.is_some() && steps <= 8 && guidance <= 1.01;
        let split_step = (steps + 1) / 2;
        let mut cat_buf = if is_i2v_concat { vec![0.0f32; c_in * f_lat * hw] } else { Vec::new() };
        if is_i2v_concat {
            for mch in 0..4usize {
                let dst_off = ((c_out + mch) * f_lat) * hw;
                if i2v_cond.is_some() {
                    cat_buf[dst_off..dst_off + hw].fill(1.0);
                }
            }
            if let Some(cy) = i2v_cond {
                let expect = c_out * f_lat * hw;
                let copy_n = cy.len().min(expect);
                let dst_base = (c_out + 4) * f_lat * hw;
                cat_buf[dst_base..dst_base + copy_n].copy_from_slice(&cy[..copy_n]);
            }
        }
        for i in 0..steps {
            let sig = sigmas[i];
            let dt = sigmas[i + 1] - sig;
            let patches = if is_i2v_concat {
                let lat_n = c_out * f_lat * hw;
                cat_buf[..lat_n].copy_from_slice(&lat[..lat_n]);
                crate::dit::patchify_3d(&cat_buf, c_in, f_lat, h_lat, w_lat, pt, ph, pw)
            } else {
                crate::dit::patchify_3d(&lat, c_in, f_lat, h_lat, w_lat, pt, ph, pw)
            };
            let use_low = if low_dit.is_some() {
                if use_split_step { i >= split_step } else { sig < boundary_ratio }
            } else {
                false
            };
            let active: &mut Wan22DiT = if use_low {
                low_dit.as_deref_mut().unwrap()
            } else {
                self
            };
            dev_copy_from(&mut d_in, unsafe { std::slice::from_raw_parts(patches.as_ptr() as *const u8, patches.len() * 4) }, Some(active.stream))?;
            active.forward_step(&d_in, seq_len, &d_txt, txt_len, sig, &d_cos, &d_sin, &mut d_out_c)?;
            unsafe { rad_hip::hipStreamSynchronize(active.stream) };
            dev_copy_to_host(&d_out_c, unsafe { std::slice::from_raw_parts_mut(out_c_h.as_mut_ptr() as *mut u8, out_c_h.len() * 4) })?;
            let pred_patches = if let Some(ref du) = d_uncond {
                if guidance > 1.01 {
                    active.forward_step(&d_in, seq_len, du, txt_len, sig, &d_cos, &d_sin, &mut d_out_u)?;
                    unsafe { rad_hip::hipStreamSynchronize(active.stream) };
                    dev_copy_to_host(&d_out_u, unsafe { std::slice::from_raw_parts_mut(out_u_h.as_mut_ptr() as *mut u8, out_u_h.len() * 4) })?;
                    let mut blended = vec![0.0f32; out_c_h.len()];
                    for j in 0..blended.len() {
                        blended[j] = out_u_h[j] + guidance * (out_c_h[j] - out_u_h[j]);
                    }
                    blended
                } else {
                    out_c_h.clone()
                }
            } else {
                out_c_h.clone()
            };
            let v_lat = unpatchify_wan_3d(&pred_patches, c_out, f_lat, h_lat, w_lat, pt, ph, pw);
            for (x, &v) in lat.iter_mut().zip(v_lat.iter()) {
                *x += dt * v;
            }
            if !is_i2v_concat {
                if let Some(ff) = first_frame_lat {
                    for ch in 0..c_out {
                        lat[(ch * f_lat) * hw..(ch * f_lat + 1) * hw].copy_from_slice(&ff[ch * hw..(ch + 1) * hw]);
                    }
                }
            }
        }
        Ok(lat)
    }
}
