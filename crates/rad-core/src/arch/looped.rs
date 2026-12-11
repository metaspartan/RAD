use anyhow::{anyhow, Result};
use rad_hip::{DevBuf, HipStream};
use std::path::{Path, PathBuf};
use crate::arch::standard::{StdAttn, StdKvLayer, StdLayer};
use crate::ops;
use crate::safetensors::SafetensorsFile;
use crate::weights::{dequant, dev_alloc, dev_copy_from, dev_copy_to_host, upload_f32, GpuLinear, LinearFormat};

#[derive(Debug, Clone)]
pub struct LoopAdapterOpts {
    pub path: PathBuf,
    pub depth: Option<usize>,
    pub cd_omega: Option<f32>,
    pub cd_ref: Option<String>,
}

struct PassEntryGates {
    gs_tanh: Vec<f32>,
    gm_eff: Vec<f32>,
}

struct PassMixerGates {
    gamma_eff: Vec<f32>,
    one_plus_dk_eff: Vec<f32>,
}

struct CrossPassMixer {
    layer_id: usize,
    norm_plus1: Vec<f32>,
    mix_a: GpuLinear,
    mix_b: GpuLinear,
    passes: Vec<PassMixerGates>,
}

pub struct LoopedQwen4State {
    pub core_start: usize,
    pub core_end: usize,
    pub depth: usize,
    pub hc_count: usize,
    pub hidden_size: usize,
    pub hc_dim: usize,
    pub s_hat_rms_match: bool,
    pub delta_rms_match: bool,
    pub mixer_source_layer_tap: bool,
    pub cd_omega: f32,
    pub cd_ref_first: bool,
    pub cd_rms_per_stream: bool,
    pub cd_rms_match: bool,
    norm_a_plus1: Vec<f32>,
    norm_s_plus1: Vec<f32>,
    entry_a: GpuLinear,
    entry_b: GpuLinear,
    entry_passes: Vec<PassEntryGates>,
    mixers: Vec<CrossPassMixer>,
    d_cat: DevBuf,
    d_mid: DevBuf,
    d_acc: DevBuf,
    d_xq: DevBuf,
    anchor: Vec<f32>,
    s_prev: Vec<f32>,
    cd_ref: Vec<f32>,
    taps: Vec<Vec<f32>>,
    next_taps: Vec<Vec<f32>>,
    pub(super) extra_kv: Vec<StdKvLayer>,
    pub(super) extra_conv: Vec<Option<DevBuf>>,
    pub(super) extra_gdn: Vec<Option<DevBuf>>,
}

unsafe impl Send for LoopedQwen4State {}

fn resolve_bundle_files(path: &Path) -> Result<(PathBuf, PathBuf)> {
    if path.is_file() {
        let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
        if ext.eq_ignore_ascii_case("json") {
            let st = path.with_extension("safetensors");
            if st.is_file() {
                return Ok((path.to_path_buf(), st));
            }
        } else if ext.eq_ignore_ascii_case("safetensors") {
            let js = path.with_extension("json");
            if js.is_file() {
                return Ok((js, path.to_path_buf()));
            }
        }
        anyhow::bail!("loop adapter missing matching .json/.safetensors pair for {}", path.display());
    }
    if path.is_dir() {
        for sub in ["", "loop", "mlx/default_t3", "sushi/default_t3", "mlx/default_t2", "sushi/default_t2"] {
            let d = if sub.is_empty() { path.to_path_buf() } else { path.join(sub) };
            let js = d.join("loop_adapter_mlx.json");
            let st = d.join("loop_adapter_mlx.safetensors");
            if js.is_file() && st.is_file() {
                return Ok((js, st));
            }
        }
        let js = path.join("ckpt_best.json");
        let st = path.join("ckpt_best.safetensors");
        if js.is_file() && st.is_file() {
            return Ok((js, st));
        }
    }
    anyhow::bail!("no looped Qwen4 adapter found at {}", path.display())
}

fn load_st_f32(sf: &SafetensorsFile, name: &str) -> Result<Vec<f32>> {
    let (t, b) = sf.tensor_bytes(name)?;
    Ok(dequant::decode_st_to_f32(&t.dtype, b))
}

fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    dst
}

fn load_transposed_linear(sf: &SafetensorsFile, name_t: &str, name_plain: &str) -> Result<GpuLinear> {
    let (vals, n_out, n_in) = if sf.tensors.contains_key(name_t) {
        let (t, b) = sf.tensor_bytes(name_t)?;
        let f = dequant::decode_st_to_f32(&t.dtype, b);
        let in_d = t.shape[0];
        let out_d = t.shape[1];
        (transpose_2d(&f, in_d, out_d), out_d, in_d)
    } else if sf.tensors.contains_key(name_plain) {
        let (t, b) = sf.tensor_bytes(name_plain)?;
        let f = dequant::decode_st_to_f32(&t.dtype, b);
        (f, t.shape[0], t.shape[1])
    } else {
        anyhow::bail!("missing loop linear {name_t} / {name_plain}");
    };
    Ok(GpuLinear {
        w: upload_f32(&vals)?,
        bias: None,
        fmt: LinearFormat::F32,
        n_out,
        n_in,
        lora: Vec::new(),
    })
}

fn stream_rms(xs: &[f32], eps: f32) -> f32 {
    let mut ss = 0.0f64;
    for &v in xs {
        let vf = v as f64;
        ss += vf * vf;
    }
    ((ss / (xs.len().max(1) as f64)) + eps as f64).sqrt() as f32
}

pub fn apply_workspace_entry_cpu(
    anchor: &[f32],
    s_prev: &[f32],
    norm_a_plus1: &[f32],
    norm_s_plus1: &[f32],
    gs_tanh: &[f32],
    gm_eff: &[f32],
    acc: &[f32],
    hc_count: usize,
    hidden_size: usize,
    b: usize,
    s_hat_rms_match: bool,
    delta_rms_match: bool,
    out: &mut [f32],
) {
    let hc_dim = hc_count * hidden_size;
    let eps = 1e-6f32;
    for tok in 0..b {
        for h in 0..hc_count {
            let base = tok * hc_dim + h * hidden_size;
            let wbase = h * hidden_size;
            let a_sl = &anchor[base..base + hidden_size];
            let s_sl = &s_prev[base..base + hidden_size];
            let acc_sl = &acc[base..base + hidden_size];
            let rms_a = stream_rms(a_sl, eps);
            let rms_s = stream_rms(s_sl, eps);
            let s_scale = if s_hat_rms_match { rms_a } else { 1.0f32 };
            let delta_scale = if delta_rms_match {
                let rms_acc = stream_rms(acc_sl, eps);
                rms_a / rms_acc
            } else {
                1.0f32
            };
            let _ = norm_a_plus1;
            for d in 0..hidden_size {
                let wi = wbase + d;
                let ns = (s_sl[d] / rms_s) * norm_s_plus1[wi];
                let s_hat = ns * s_scale;
                let mixed = a_sl[d] + gs_tanh[wi] * (s_hat - a_sl[d]);
                out[base + d] = mixed + gm_eff[wi] * (acc_sl[d] * delta_scale);
            }
        }
    }
}

pub fn apply_mixer_cpu(
    x: &[f32],
    one_plus_dk_eff: &[f32],
    gamma_eff: &[f32],
    acc: &[f32],
    hc_count: usize,
    hidden_size: usize,
    b: usize,
    delta_rms_match: bool,
    out: &mut [f32],
) {
    let hc_dim = hc_count * hidden_size;
    let eps = 1e-6f32;
    for tok in 0..b {
        for h in 0..hc_count {
            let base = tok * hc_dim + h * hidden_size;
            let wbase = h * hidden_size;
            let x_sl = &x[base..base + hidden_size];
            let acc_sl = &acc[base..base + hidden_size];
            let delta_scale = if delta_rms_match {
                let rms_x = stream_rms(x_sl, eps);
                let rms_acc = stream_rms(acc_sl, eps);
                rms_x / rms_acc
            } else {
                1.0f32
            };
            for d in 0..hidden_size {
                let wi = wbase + d;
                out[base + d] = one_plus_dk_eff[wi] * x_sl[d] + gamma_eff[wi] * (acc_sl[d] * delta_scale);
            }
        }
    }
}

impl LoopedQwen4State {
    pub(super) fn load(
        opts: &LoopAdapterOpts,
        layers: &[StdLayer],
        k_bytes: usize,
        v_bytes: usize,
        max_batch: usize,
    ) -> Result<Self> {
        let (json_path, st_path) = resolve_bundle_files(&opts.path)?;
        let root: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&json_path)?)?;
        let lc = root.get("loop_config").unwrap_or(&root);
        let core_start = lc["core_start"].as_u64().ok_or_else(|| anyhow!("missing core_start"))? as usize;
        let core_end = lc["core_end"].as_u64().ok_or_else(|| anyhow!("missing core_end"))? as usize;
        let default_passes = lc["num_passes"].as_u64().unwrap_or(3) as usize;
        let depth = opts.depth.unwrap_or(default_passes).max(1);
        let hc_count = lc["hc_count"].as_u64().unwrap_or(4) as usize;
        let hidden_size = lc["hidden_size"].as_u64().unwrap_or(2048) as usize;
        let hc_dim = hc_count * hidden_size;
        let s_hat_rms_match = lc.get("s_hat_mode").and_then(|v| v.as_str()).unwrap_or("rms_match") == "rms_match";
        let delta_rms_match = lc.get("delta_rms_match").and_then(|v| v.as_bool()).unwrap_or(false);
        let sushi_compat = root.get("sushi_compat").and_then(|v| v.as_bool()).unwrap_or(false);
        let mixer_source_layer_tap = lc.get("mixer_source").and_then(|v| v.as_str()).unwrap_or("core_exit") == "layer_tap";
        let cd_omega = opts.cd_omega.unwrap_or_else(|| lc.get("loop_cd_omega").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32);
        let cd_ref_str = opts
            .cd_ref
            .as_deref()
            .or_else(|| lc.get("loop_cd_ref").and_then(|v| v.as_str()))
            .unwrap_or("first");
        let cd_ref_first = cd_ref_str == "first";
        let cd_rms_per_stream = lc.get("loop_cd_rms_mode").and_then(|v| v.as_str()).unwrap_or("per_stream") == "per_stream";
        let cd_rms_match = lc.get("loop_cd_rms_match").and_then(|v| v.as_bool()).unwrap_or(true);
        let mixer_layers: Vec<usize> = lc
            .get("mixer_layers")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_u64().map(|u| u as usize)).collect())
            .unwrap_or_default();

        if core_start >= core_end || core_end > layers.len() {
            anyhow::bail!("invalid loop core range {core_start}..{core_end} for {} layers", layers.len());
        }

        let sf = SafetensorsFile::open(&st_path)?;
        let load_norm_p1 = |k1: &str, k2: &str| -> Result<Vec<f32>> {
            let mut v = if sf.tensors.contains_key(k1) {
                load_st_f32(&sf, k1)?
            } else {
                load_st_f32(&sf, k2)?
            };
            for x in &mut v {
                *x += 1.0f32;
            }
            Ok(v)
        };
        let norm_a_plus1 = load_norm_p1("workspace_entry.norm_a.weight", "entry.norm_a.weight")?;
        let norm_s_plus1 = load_norm_p1("workspace_entry.norm_s.weight", "entry.norm_s.weight")?;
        let entry_a = load_transposed_linear(&sf, "workspace_entry.entry_a_t", "workspace_entry.entry_a.weight")?;
        let entry_b = load_transposed_linear(&sf, "workspace_entry.entry_b_t", "workspace_entry.entry_b.weight")?;
        let max_rank = entry_a.n_out;

        let mut entry_passes: Vec<PassEntryGates> = Vec::new();
        for p in 1..depth {
            let gs_key = format!("pass.{p}.workspace_entry.gs_tanh");
            let gs_raw_key = format!("pass.{p}.workspace_entry.gs");
            let gs_tanh = if sf.tensors.contains_key(&gs_key) {
                load_st_f32(&sf, &gs_key)?
            } else if sf.tensors.contains_key(&gs_raw_key) {
                load_st_f32(&sf, &gs_raw_key)?.into_iter().map(|v| v.tanh()).collect()
            } else if !entry_passes.is_empty() {
                entry_passes.last().unwrap().gs_tanh.clone()
            } else {
                vec![0.0f32; hc_dim]
            };
            let gm_tanh_key = format!("pass.{p}.workspace_entry.gm_tanh");
            let gm_key = format!("pass.{p}.workspace_entry.gm");
            let gm_eff = if sf.tensors.contains_key(&gm_tanh_key) {
                load_st_f32(&sf, &gm_tanh_key)?
            } else if sf.tensors.contains_key(&gm_key) {
                let raw = load_st_f32(&sf, &gm_key)?;
                if delta_rms_match && !sushi_compat {
                    raw.into_iter().map(|v| v.tanh()).collect()
                } else {
                    raw
                }
            } else if !entry_passes.is_empty() {
                entry_passes.last().unwrap().gm_eff.clone()
            } else {
                vec![0.0f32; hc_dim]
            };
            entry_passes.push(PassEntryGates { gs_tanh, gm_eff });
        }

        let mut mixers = Vec::with_capacity(mixer_layers.len());
        let mut max_r = max_rank;
        for &lid in &mixer_layers {
            let norm_plus1 = load_norm_p1(&format!("mixer.{lid}.norm.weight"), &format!("mixers.{lid}.norm.weight"))?;
            let mix_a = load_transposed_linear(&sf, &format!("mixer.{lid}.mix_a_t"), &format!("mixer.{lid}.mix_a.weight"))?;
            let mix_b = load_transposed_linear(&sf, &format!("mixer.{lid}.mix_b_t"), &format!("mixer.{lid}.mix_b.weight"))?;
            max_r = max_r.max(mix_a.n_out);
            let mut passes: Vec<PassMixerGates> = Vec::new();
            for p in 1..depth {
                let g_tanh_k = format!("pass.{p}.mixer.{lid}.gamma_tanh");
                let g_k = format!("pass.{p}.mixer.{lid}.gamma");
                let gamma_eff = if sf.tensors.contains_key(&g_tanh_k) {
                    load_st_f32(&sf, &g_tanh_k)?
                } else if sf.tensors.contains_key(&g_k) {
                    let raw = load_st_f32(&sf, &g_k)?;
                    if delta_rms_match && !sushi_compat {
                        raw.into_iter().map(|v| v.tanh()).collect()
                    } else {
                        raw
                    }
                } else if !passes.is_empty() {
                    passes.last().unwrap().gamma_eff.clone()
                } else {
                    vec![0.0f32; hc_dim]
                };
                let dk_tanh_k = format!("pass.{p}.mixer.{lid}.one_plus_dkappa_tanh");
                let dk_k = format!("pass.{p}.mixer.{lid}.one_plus_dkappa");
                let one_plus_dk_eff = if sf.tensors.contains_key(&dk_tanh_k) {
                    load_st_f32(&sf, &dk_tanh_k)?
                } else if sf.tensors.contains_key(&dk_k) {
                    let raw = load_st_f32(&sf, &dk_k)?;
                    if delta_rms_match && !sushi_compat {
                        raw.into_iter().map(|v| 1.0f32 + (v - 1.0f32).tanh()).collect()
                    } else {
                        raw
                    }
                } else if !passes.is_empty() {
                    passes.last().unwrap().one_plus_dk_eff.clone()
                } else {
                    vec![1.0f32; hc_dim]
                };
                passes.push(PassMixerGates { gamma_eff, one_plus_dk_eff });
            }
            mixers.push(CrossPassMixer { layer_id: lid, norm_plus1, mix_a, mix_b, passes });
        }

        let core_len = core_end - core_start;
        let extra_passes = depth.saturating_sub(1);
        let extra_slots = extra_passes * core_len;
        let mut extra_kv = Vec::with_capacity(extra_slots);
        let mut extra_conv = Vec::with_capacity(extra_slots);
        let mut extra_gdn = Vec::with_capacity(extra_slots);
        for _ in 0..extra_passes {
            for li in core_start..core_end {
                match &layers[li].attn {
                    StdAttn::Gdn(gdn) => {
                        extra_kv.push(StdKvLayer { k: dev_alloc(16)?, v: dev_alloc(16)? });
                        let cdim = gdn.n_k_heads * gdn.head_dim * 2 + gdn.n_v_heads * gdn.head_dim;
                        let cb = cdim * gdn.d_conv.saturating_sub(1).max(1) * 4;
                        let mut c_buf = dev_alloc(cb)?;
                        dev_copy_from(&mut c_buf, &vec![0u8; cb], None)?;
                        extra_conv.push(Some(c_buf));
                        let sb = gdn.n_v_heads * gdn.head_dim * gdn.head_dim * 4;
                        let mut s_buf = dev_alloc(sb)?;
                        dev_copy_from(&mut s_buf, &vec![0u8; sb], None)?;
                        extra_gdn.push(Some(s_buf));
                    }
                    StdAttn::ShortConv(sc) => {
                        extra_kv.push(StdKvLayer { k: dev_alloc(16)?, v: dev_alloc(16)? });
                        let cb = sc.out_proj.n_in * sc.l_cache.saturating_sub(1).max(1) * 4;
                        let mut c_buf = dev_alloc(cb)?;
                        dev_copy_from(&mut c_buf, &vec![0u8; cb], None)?;
                        extra_conv.push(Some(c_buf));
                        extra_gdn.push(None);
                    }
                    _ => {
                        extra_kv.push(StdKvLayer { k: dev_alloc(k_bytes)?, v: dev_alloc(v_bytes)? });
                        extra_conv.push(None);
                        extra_gdn.push(None);
                    }
                }
            }
        }

        let n_mix = mixers.len();
        Ok(Self {
            core_start,
            core_end,
            depth,
            hc_count,
            hidden_size,
            hc_dim,
            s_hat_rms_match,
            delta_rms_match,
            mixer_source_layer_tap,
            cd_omega,
            cd_ref_first,
            cd_rms_per_stream,
            cd_rms_match,
            norm_a_plus1,
            norm_s_plus1,
            entry_a,
            entry_b,
            entry_passes,
            mixers,
            d_cat: dev_alloc(max_batch * 2 * hc_dim * 4)?,
            d_mid: dev_alloc(max_batch * max_r.max(32) * 4)?,
            d_acc: dev_alloc(max_batch * hc_dim * 4)?,
            d_xq: dev_alloc(max_batch * ((2 * hc_dim) / 32) * 40)?,
            anchor: Vec::new(),
            s_prev: Vec::new(),
            cd_ref: Vec::new(),
            taps: vec![Vec::new(); n_mix],
            next_taps: vec![Vec::new(); n_mix],
            extra_kv,
            extra_conv,
            extra_gdn,
        })
    }

    pub fn core_len(&self) -> usize {
        self.core_end - self.core_start
    }

    pub fn slot_index(&self, pass: usize, li: usize) -> usize {
        (pass - 1) * self.core_len() + (li - self.core_start)
    }

    pub fn mixer_index_of(&self, li: usize) -> Option<usize> {
        self.mixers.iter().position(|m| m.layer_id == li)
    }

    pub(super) fn reset(&mut self, s: HipStream, layers: &[StdLayer]) {
        let cl = self.core_len();
        for p in 1..self.depth {
            for rel in 0..cl {
                let li = self.core_start + rel;
                let slot = (p - 1) * cl + rel;
                if let (Some(buf), StdAttn::Gdn(gdn)) = (self.extra_conv[slot].as_mut(), &layers[li].attn) {
                    let cdim = gdn.n_k_heads * gdn.head_dim * 2 + gdn.n_v_heads * gdn.head_dim;
                    let n = (cdim * gdn.d_conv.saturating_sub(1).max(1)) as i32;
                    unsafe { ops::rad_zero_f32(s, buf.ptr as *mut f32, n) };
                }
                if let (Some(buf), StdAttn::Gdn(gdn)) = (self.extra_gdn[slot].as_mut(), &layers[li].attn) {
                    let n = (gdn.n_v_heads * gdn.head_dim * gdn.head_dim) as i32;
                    unsafe { ops::rad_zero_f32(s, buf.ptr as *mut f32, n) };
                }
                if let (Some(buf), StdAttn::ShortConv(sc)) = (self.extra_conv[slot].as_mut(), &layers[li].attn) {
                    let n = (sc.out_proj.n_in * sc.l_cache.saturating_sub(1).max(1)) as i32;
                    unsafe { ops::rad_zero_f32(s, buf.ptr as *mut f32, n) };
                }
            }
        }
    }

    fn copy_streams_to_host(s: HipStream, streams: &DevBuf, dst: &mut Vec<f32>, elems: usize) -> Result<()> {
        unsafe { rad_hip::hipStreamSynchronize(s) };
        dst.resize(elems, 0.0);
        let raw = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, elems * 4) };
        dev_copy_to_host(streams, raw)
    }

    pub fn save_anchor(&mut self, s: HipStream, streams: &DevBuf, b: usize) -> Result<()> {
        Self::copy_streams_to_host(s, streams, &mut self.anchor, b * self.hc_dim)
    }

    pub fn save_core_exit(&mut self, s: HipStream, pass: usize, streams: &DevBuf, b: usize) -> Result<()> {
        let elems = b * self.hc_dim;
        Self::copy_streams_to_host(s, streams, &mut self.s_prev, elems)?;
        if self.cd_omega != 0.0 {
            if (self.cd_ref_first && pass == 0) || (!self.cd_ref_first && pass + 2 == self.depth) {
                self.cd_ref.clone_from(&self.s_prev);
            }
        }
        if self.mixer_source_layer_tap {
            for i in 0..self.mixers.len() {
                std::mem::swap(&mut self.taps[i], &mut self.next_taps[i]);
            }
        }
        Ok(())
    }

    pub fn save_layer_tap(&mut self, s: HipStream, mixer_idx: usize, streams: &DevBuf, b: usize) -> Result<()> {
        if self.mixer_source_layer_tap {
            Self::copy_streams_to_host(s, streams, &mut self.next_taps[mixer_idx], b * self.hc_dim)?;
        }
        Ok(())
    }

    pub fn apply_workspace_entry(&mut self, s: HipStream, pass: usize, streams: &mut DevBuf, b: usize) -> Result<()> {
        let elems = b * self.hc_dim;
        let eps = 1e-6f32;
        let mut cat = vec![0.0f32; b * 2 * self.hc_dim];
        for tok in 0..b {
            for h in 0..self.hc_count {
                let base = tok * self.hc_dim + h * self.hidden_size;
                let wbase = h * self.hidden_size;
                let a_sl = &self.anchor[base..base + self.hidden_size];
                let s_sl = &self.s_prev[base..base + self.hidden_size];
                let rms_a = stream_rms(a_sl, eps);
                let rms_s = stream_rms(s_sl, eps);
                let cat_a = tok * 2 * self.hc_dim + h * self.hidden_size;
                let cat_s = cat_a + self.hc_dim;
                for d in 0..self.hidden_size {
                    let wi = wbase + d;
                    cat[cat_a + d] = (a_sl[d] / rms_a) * self.norm_a_plus1[wi];
                    cat[cat_s + d] = (s_sl[d] / rms_s) * self.norm_s_plus1[wi];
                }
            }
        }
        let cat_raw = unsafe { std::slice::from_raw_parts(cat.as_ptr() as *const u8, cat.len() * 4) };
        dev_copy_from(&mut self.d_cat, cat_raw, Some(s))?;
        self.entry_a.matmul(s, self.d_cat.ptr as *const f32, self.d_xq.ptr, self.d_mid.ptr as *mut f32, b)?;
        self.entry_b.matmul(s, self.d_mid.ptr as *const f32, self.d_xq.ptr, self.d_acc.ptr as *mut f32, b)?;
        let mut acc = Vec::new();
        Self::copy_streams_to_host(s, &self.d_acc, &mut acc, elems)?;
        let gates = &self.entry_passes[(pass - 1).min(self.entry_passes.len() - 1)];
        let mut out = vec![0.0f32; elems];
        apply_workspace_entry_cpu(
            &self.anchor,
            &self.s_prev,
            &self.norm_a_plus1,
            &self.norm_s_plus1,
            &gates.gs_tanh,
            &gates.gm_eff,
            &acc,
            self.hc_count,
            self.hidden_size,
            b,
            self.s_hat_rms_match,
            self.delta_rms_match,
            &mut out,
        );
        let out_raw = unsafe { std::slice::from_raw_parts(out.as_ptr() as *const u8, elems * 4) };
        dev_copy_from(streams, out_raw, Some(s))
    }

    pub fn apply_mixer(&mut self, s: HipStream, pass: usize, mixer_idx: usize, streams: &mut DevBuf, b: usize) -> Result<()> {
        let elems = b * self.hc_dim;
        let eps = 1e-6f32;
        let mut x_host = Vec::new();
        Self::copy_streams_to_host(s, streams, &mut x_host, elems)?;
        let src_s = if self.mixer_source_layer_tap && self.taps[mixer_idx].len() >= elems {
            &self.taps[mixer_idx]
        } else {
            &self.s_prev
        };
        let mx = &self.mixers[mixer_idx];
        let mut nsrc = vec![0.0f32; elems];
        for tok in 0..b {
            for h in 0..self.hc_count {
                let base = tok * self.hc_dim + h * self.hidden_size;
                let wbase = h * self.hidden_size;
                let s_sl = &src_s[base..base + self.hidden_size];
                let rms = stream_rms(s_sl, eps);
                for d in 0..self.hidden_size {
                    nsrc[base + d] = (s_sl[d] / rms) * mx.norm_plus1[wbase + d];
                }
            }
        }
        let nsrc_raw = unsafe { std::slice::from_raw_parts(nsrc.as_ptr() as *const u8, elems * 4) };
        dev_copy_from(&mut self.d_cat, nsrc_raw, Some(s))?;
        mx.mix_a.matmul(s, self.d_cat.ptr as *const f32, self.d_xq.ptr, self.d_mid.ptr as *mut f32, b)?;
        mx.mix_b.matmul(s, self.d_mid.ptr as *const f32, self.d_xq.ptr, self.d_acc.ptr as *mut f32, b)?;
        let mut acc = Vec::new();
        Self::copy_streams_to_host(s, &self.d_acc, &mut acc, elems)?;
        let gates = &mx.passes[(pass - 1).min(mx.passes.len() - 1)];
        let mut out = vec![0.0f32; elems];
        apply_mixer_cpu(
            &x_host,
            &gates.one_plus_dk_eff,
            &gates.gamma_eff,
            &acc,
            self.hc_count,
            self.hidden_size,
            b,
            self.delta_rms_match,
            &mut out,
        );
        let out_raw = unsafe { std::slice::from_raw_parts(out.as_ptr() as *const u8, elems * 4) };
        dev_copy_from(streams, out_raw, Some(s))
    }

    pub fn apply_loop_cd(&mut self, s: HipStream, streams: &mut DevBuf, b: usize) -> Result<()> {
        if self.cd_omega == 0.0 || self.cd_ref.len() < b * self.hc_dim {
            return Ok(());
        }
        let elems = b * self.hc_dim;
        let eps = 1e-6f32;
        let mut hf = Vec::new();
        Self::copy_streams_to_host(s, streams, &mut hf, elems)?;
        let mut out = vec![0.0f32; elems];
        let om = self.cd_omega;
        for tok in 0..b {
            let tbase = tok * self.hc_dim;
            if self.cd_rms_per_stream {
                for h in 0..self.hc_count {
                    let base = tbase + h * self.hidden_size;
                    for d in 0..self.hidden_size {
                        let i = base + d;
                        out[i] = hf[i] + om * (hf[i] - self.cd_ref[i]);
                    }
                    if self.cd_rms_match {
                        let rf = stream_rms(&hf[base..base + self.hidden_size], eps);
                        let ro = stream_rms(&out[base..base + self.hidden_size], eps);
                        let sc = rf / ro;
                        for d in 0..self.hidden_size {
                            out[base + d] *= sc;
                        }
                    }
                }
            } else {
                for i in tbase..tbase + self.hc_dim {
                    out[i] = hf[i] + om * (hf[i] - self.cd_ref[i]);
                }
                if self.cd_rms_match {
                    let rf = stream_rms(&hf[tbase..tbase + self.hc_dim], eps);
                    let ro = stream_rms(&out[tbase..tbase + self.hc_dim], eps);
                    let sc = rf / ro;
                    for i in tbase..tbase + self.hc_dim {
                        out[i] *= sc;
                    }
                }
            }
        }
        let out_raw = unsafe { std::slice::from_raw_parts(out.as_ptr() as *const u8, elems * 4) };
        dev_copy_from(streams, out_raw, Some(s))
    }
}

impl crate::arch::standard::StandardLlm {
    pub fn attach_loop_adapter(&mut self, opts: &LoopAdapterOpts) -> Result<()> {
        if self.hc.is_none() {
            anyhow::bail!("loop adapter requires a Qwen4 HyperConnection model");
        }
        let (k_bytes, v_bytes) = Self::kv_layer_bytes(self.max_ctx, self.cfg.n_head_kv, self.cfg.head_dim, self.kv_tq_bits);
        let lp = LoopedQwen4State::load(opts, &self.layers, k_bytes, v_bytes, self.max_batch)?;
        self.looped = Some(lp);
        self.decode_graph = None;
        self.graph_state = 3;
        Ok(())
    }

    pub(super) fn reset_looped(&mut self) {
        if let Some(ref mut lp) = self.looped {
            lp.reset(self.stream, &self.layers);
        }
    }

    pub(super) fn build_visit_schedule(&self) -> Vec<(usize, usize)> {
        let n = self.layers.len();
        let Some(ref lp) = self.looped else {
            return (0..n).map(|li| (li, 0)).collect();
        };
        let mut out = Vec::with_capacity(n + lp.core_len() * lp.depth.saturating_sub(1));
        for li in 0..lp.core_start.min(n) {
            out.push((li, 0));
        }
        for pass in 0..lp.depth {
            for li in lp.core_start..lp.core_end.min(n) {
                out.push((li, pass));
            }
        }
        for li in lp.core_end..n {
            out.push((li, 0));
        }
        out
    }

    pub(super) fn loop_before_visit(&mut self, li: usize, pass: usize, b: usize) -> Result<()> {
        let Some(ref mut lp) = self.looped else {
            return Ok(());
        };
        let s = self.stream;
        if let Some(ref mut hc) = self.hc {
            if li == lp.core_start {
                if pass == 0 {
                    lp.save_anchor(s, &hc.streams, b)?;
                } else {
                    lp.apply_workspace_entry(s, pass, &mut hc.streams, b)?;
                }
            }
            if pass >= 1 {
                if let Some(mi) = lp.mixer_index_of(li) {
                    lp.apply_mixer(s, pass, mi, &mut hc.streams, b)?;
                }
            }
        }
        if pass >= 1 && li >= lp.core_start && li < lp.core_end {
            let slot = lp.slot_index(pass, li);
            std::mem::swap(&mut self.kv[li], &mut lp.extra_kv[slot]);
            std::mem::swap(&mut self.conv_states[li], &mut lp.extra_conv[slot]);
            std::mem::swap(&mut self.gdn_ssm_states[li], &mut lp.extra_gdn[slot]);
        }
        Ok(())
    }

    pub(super) fn loop_after_visit(&mut self, li: usize, pass: usize, b: usize) -> Result<()> {
        let Some(ref mut lp) = self.looped else {
            return Ok(());
        };
        if pass >= 1 && li >= lp.core_start && li < lp.core_end {
            let slot = lp.slot_index(pass, li);
            std::mem::swap(&mut self.kv[li], &mut lp.extra_kv[slot]);
            std::mem::swap(&mut self.conv_states[li], &mut lp.extra_conv[slot]);
            std::mem::swap(&mut self.gdn_ssm_states[li], &mut lp.extra_gdn[slot]);
        }
        let s = self.stream;
        if let Some(ref mut hc) = self.hc {
            if li >= lp.core_start && li < lp.core_end {
                if let Some(mi) = lp.mixer_index_of(li) {
                    if pass + 1 < lp.depth {
                        lp.save_layer_tap(s, mi, &hc.streams, b)?;
                    }
                }
                if li + 1 == lp.core_end {
                    lp.save_core_exit(s, pass, &hc.streams, b)?;
                    if pass + 1 == lp.depth {
                        lp.apply_loop_cd(s, &mut hc.streams, b)?;
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_entry_and_mixer_delta_rms_match() {
        let hc = 2usize;
        let d = 4usize;
        let a = vec![1.0f32, -2.0, 3.0, -4.0, 0.5, 0.5, -0.5, -0.5];
        let s = vec![2.0f32, -4.0, 6.0, -8.0, 1.0, 1.0, -1.0, -1.0];
        let na = vec![1.0f32; hc * d];
        let ns = vec![1.0f32; hc * d];
        let gs = vec![0.25f32; hc * d];
        let gm = vec![0.1f32; hc * d];
        let acc = vec![0.1f32, 0.2, -0.1, 0.0, 0.05, -0.05, 0.05, -0.05];
        let mut out = vec![0.0f32; hc * d];
        apply_workspace_entry_cpu(&a, &s, &na, &ns, &gs, &gm, &acc, hc, d, 1, true, true, &mut out);
        let rms_a0 = stream_rms(&a[0..4], 1e-6);
        let rms_acc0 = stream_rms(&acc[0..4], 1e-6);
        let expected0 = a[0] + 0.1 * (acc[0] * rms_a0 / rms_acc0);
        assert!((out[0] - expected0).abs() < 1e-4, "out0={} exp={}", out[0], expected0);

        let dk = vec![1.05f32; hc * d];
        let gamma = vec![0.02f32; hc * d];
        let mut mout = vec![0.0f32; hc * d];
        apply_mixer_cpu(&a, &dk, &gamma, &acc, hc, d, 1, true, &mut mout);
        let exp_m0 = 1.05 * a[0] + 0.02 * (acc[0] * rms_a0 / rms_acc0);
        assert!((mout[0] - exp_m0).abs() < 1e-4, "mout0={} exp={}", mout[0], exp_m0);
    }
}
