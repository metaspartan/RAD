use anyhow::{anyhow, bail, Result};
use rad_hip::DevBuf;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use crate::arch::ops_ext;
use crate::arch::standard::StandardLlm;
use crate::pt_loader::{f32_to_bf16_scalar, PtArchive};
use crate::safetensors::SafetensorsFile;
use crate::weights::{
    convert_bf16_host_to_gpu_q4, dev_alloc, dev_copy_from, dev_copy_to_host, upload_bytes,
    upload_f32, GpuLinear, LinearFormat,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GruFeedbackMode {
    Token,
    Feature,
}

impl Default for GruFeedbackMode {
    fn default() -> Self {
        GruFeedbackMode::Token
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DStreamerConfig {
    pub model: Option<String>,
    pub n_adapter_layers: usize,
    pub adapter_q_heads: usize,
    pub adapter_mlp_rank: usize,
    pub adapter_depth_map: Vec<usize>,
    pub window_size: usize,
    pub n_mask: usize,
    pub attn_window: usize,
    pub mask_id: i32,
    pub gru_hidden: Option<usize>,
    pub feedback: GruFeedbackMode,
    pub step: Option<u64>,
}

pub fn default_depth_map_for_layers(n_adapter_layers: usize, kv_layers: &[usize]) -> Vec<usize> {
    if n_adapter_layers == 0 || kv_layers.is_empty() {
        return Vec::new();
    }
    let n_kv = kv_layers.len();
    let stride = (n_kv / n_adapter_layers).max(1);
    (0..n_adapter_layers)
        .map(|i| kv_layers[(i * stride).min(n_kv - 1)])
        .collect()
}

pub fn verify_accept_chain_greedy(draft_tokens: &[i32], target_preds: &[i32]) -> (usize, i32) {
    let k = draft_tokens.len().min(target_preds.len());
    if k == 0 {
        return (0, 0);
    }
    let mut n_emit = 1usize;
    for j in 0..(k - 1) {
        if target_preds[j] == draft_tokens[j + 1] {
            n_emit += 1;
        } else {
            return (n_emit, target_preds[j]);
        }
    }
    (n_emit, target_preds[k - 1])
}

pub struct DStreamerVerifyResult {
    pub accepted_tokens: Vec<i32>,
    pub next_pending: i32,
    pub drafted: usize,
}

enum WeightSourceKind {
    Pt(PtArchive),
    Safetensors(SafetensorsFile),
}

impl WeightSourceKind {
    fn open(path: &Path) -> Result<Self> {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext == "safetensors" {
            Ok(WeightSourceKind::Safetensors(SafetensorsFile::open(path)?))
        } else {
            Ok(WeightSourceKind::Pt(PtArchive::open(path)?))
        }
    }

    fn tensor_names(&self) -> Vec<String> {
        match self {
            WeightSourceKind::Pt(pt) => pt.tensors.keys().cloned().collect(),
            WeightSourceKind::Safetensors(st) => st.tensors.keys().cloned().collect(),
        }
    }

    fn find_key(&self, candidates: &[&str]) -> Option<String> {
        for &c in candidates {
            match self {
                WeightSourceKind::Pt(pt) => {
                    if pt.get(c).is_some() {
                        return Some(c.to_string());
                    }
                }
                WeightSourceKind::Safetensors(st) => {
                    if st.tensors.contains_key(c) {
                        return Some(c.to_string());
                    }
                }
            }
        }
        None
    }

    fn load_f32(&self, candidates: &[&str]) -> Result<(Vec<usize>, Vec<f32>)> {
        let key = self
            .find_key(candidates)
            .ok_or_else(|| anyhow!("missing dStreamer tensor (tried {:?})", candidates))?;
        match self {
            WeightSourceKind::Pt(pt) => pt.load_f32(&key),
            WeightSourceKind::Safetensors(st) => {
                let (info, bytes) = st.tensor_bytes(&key)?;
                let n: usize = info.shape.iter().product();
                let mut out = vec![0.0f32; n];
                match info.dtype.as_str() {
                    "F32" => {
                        for i in 0..n {
                            let o = i * 4;
                            out[i] = f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
                        }
                    }
                    "BF16" => {
                        for i in 0..n {
                            let o = i * 2;
                            let bits = (u16::from_le_bytes([bytes[o], bytes[o + 1]]) as u32) << 16;
                            out[i] = f32::from_bits(bits);
                        }
                    }
                    "F16" => {
                        for i in 0..n {
                            let o = i * 2;
                            let h = u16::from_le_bytes([bytes[o], bytes[o + 1]]);
                            out[i] = crate::pt_loader::f16_to_f32_scalar(h);
                        }
                    }
                    other => bail!("unsupported safetensors dtype {other} for {key}"),
                }
                Ok((info.shape.clone(), out))
            }
        }
    }

    fn load_bf16(&self, candidates: &[&str]) -> Result<(Vec<usize>, Vec<u16>)> {
        let key = self
            .find_key(candidates)
            .ok_or_else(|| anyhow!("missing dStreamer tensor (tried {:?})", candidates))?;
        match self {
            WeightSourceKind::Pt(pt) => pt.load_bf16(&key),
            WeightSourceKind::Safetensors(st) => {
                let (info, bytes) = st.tensor_bytes(&key)?;
                if info.dtype == "BF16" {
                    let n: usize = info.shape.iter().product();
                    let mut out = vec![0u16; n];
                    for i in 0..n {
                        out[i] = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
                    }
                    return Ok((info.shape.clone(), out));
                }
                let (shape, f32s) = self.load_f32(&[&key])?;
                let out: Vec<u16> = f32s.into_iter().map(f32_to_bf16_scalar).collect();
                Ok((shape, out))
            }
        }
    }

    fn pt_metadata(&self) -> Option<&serde_json::Value> {
        match self {
            WeightSourceKind::Pt(pt) => Some(&pt.metadata),
            WeightSourceKind::Safetensors(_) => None,
        }
    }
}

fn load_linear_from_src(
    src: &WeightSourceKind,
    w_cands: &[&str],
    b_cands: &[&str],
    use_q4: bool,
) -> Result<GpuLinear> {
    let (shape, bf16) = src.load_bf16(w_cands)?;
    if shape.len() != 2 {
        bail!("expected 2D weight for {:?}, got {:?}", w_cands, shape);
    }
    let n_out = shape[0];
    let n_in = shape[1];
    let bf16_bytes = unsafe { std::slice::from_raw_parts(bf16.as_ptr() as *const u8, bf16.len() * 2) };
    let (w, fmt) = if use_q4 && (n_in & 31) == 0 {
        (convert_bf16_host_to_gpu_q4(bf16_bytes, n_out, n_in)?, LinearFormat::Q4_0)
    } else {
        (upload_bytes(bf16_bytes)?, LinearFormat::Bf16)
    };
    let bias = if !b_cands.is_empty() && src.find_key(b_cands).is_some() {
        let (_, bv) = src.load_f32(b_cands)?;
        Some(upload_f32(&bv)?)
    } else {
        None
    };
    Ok(GpuLinear {
        w,
        bias,
        fmt,
        n_out,
        n_in,
        lora: Vec::new(),
    })
}

struct DStreamerAdapterLayer {
    target_layer_idx: usize,
    input_layernorm: DevBuf,
    post_attn_layernorm: DevBuf,
    q_norm: Option<DevBuf>,
    k_norm: Option<DevBuf>,
    q_proj: GpuLinear,
    k_proj: GpuLinear,
    v_proj: GpuLinear,
    o_proj: GpuLinear,
    gate_up_proj: GpuLinear,
    down_proj: GpuLinear,
}

struct DStreamerGruHead {
    gru_hidden: usize,
    feedback: GruFeedbackMode,
    w_ih: GpuLinear,
    w_hh: GpuLinear,
    b_ih: DevBuf,
    b_hh: DevBuf,
    to_logit: GpuLinear,
    g_a: DevBuf,
    g_b: DevBuf,
    gru_x: DevBuf,
    gru_ih: DevBuf,
    gru_hh: DevBuf,
    prev_emb: DevBuf,
    resid: DevBuf,
    feat_stack: DevBuf,
    d_prev_tok: DevBuf,
    d_draft_toks: DevBuf,
}

pub struct DStreamerDrafter {
    pub cfg: DStreamerConfig,
    pub n_embd: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub mlp_rank: usize,
    pub rms_eps: f32,
    layers: Vec<DStreamerAdapterLayer>,
    adapter_norm: DevBuf,
    gru: Option<DStreamerGruHead>,
    q4_draft_head: Option<GpuLinear>,
    d_mask_ids: DevBuf,
    d_pos_ids: DevBuf,
    x: DevBuf,
    x_norm: DevBuf,
    xq: DevBuf,
    q: DevBuf,
    k: DevBuf,
    v: DevBuf,
    attn_out: DevBuf,
    proj_out: DevBuf,
    gate_up: DevBuf,
    mlp_act: DevBuf,
    h_out: DevBuf,
}

unsafe impl Send for DStreamerDrafter {}

fn resolve_dstreamer_files(path: &Path) -> Result<(PathBuf, Option<PathBuf>, Option<PathBuf>)> {
    if path.is_file() {
        let dir = path.parent().unwrap_or_else(|| Path::new("."));
        let cfg = ["config.json", "mlx_config.json", "adapter_config.json"]
            .iter()
            .map(|f| dir.join(f))
            .find(|p| p.exists());
        let head = ["head.pt", "head.safetensors"]
            .iter()
            .map(|f| dir.join(f))
            .find(|p| p.exists());
        return Ok((path.to_path_buf(), head, cfg));
    }
    if !path.is_dir() {
        bail!("dStreamer path does not exist: {}", path.display());
    }
    let adapter = ["adapter.pt", "adapter.safetensors"]
        .iter()
        .map(|f| path.join(f))
        .find(|p| p.exists())
        .or_else(|| {
            std::fs::read_dir(path)
                .ok()?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .find(|p| {
                    let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
                    n.contains("adapter") && (n.ends_with(".pt") || n.ends_with(".safetensors"))
                })
        })
        .ok_or_else(|| anyhow!("no adapter.pt or adapter.safetensors found in {}", path.display()))?;
    let head = ["head.pt", "head.safetensors"]
        .iter()
        .map(|f| path.join(f))
        .find(|p| p.exists())
        .or_else(|| {
            std::fs::read_dir(path)
                .ok()?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .find(|p| {
                    let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
                    n.contains("head") && (n.ends_with(".pt") || n.ends_with(".safetensors"))
                })
        });
    let cfg = ["config.json", "mlx_config.json", "adapter_config.json"]
        .iter()
        .map(|f| path.join(f))
        .find(|p| p.exists());
    Ok((adapter, head, cfg))
}

fn infer_n_adapter_layers(names: &[String]) -> Option<usize> {
    let mut max_idx: Option<usize> = None;
    for name in names {
        for marker in ["adapter_layers.", "layers."] {
            if let Some(pos) = name.find(marker) {
                let rest = &name[pos + marker.len()..];
                if let Some(dot) = rest.find('.') {
                    if let Ok(idx) = rest[..dot].parse::<usize>() {
                        max_idx = Some(max_idx.map_or(idx, |m| m.max(idx)));
                    }
                }
            }
        }
    }
    max_idx.map(|m| m + 1)
}

impl DStreamerDrafter {
    pub fn load(path: &Path, target: &StandardLlm, prefer_q4: bool) -> Result<Self> {
        let (adapter_path, head_path, cfg_path) = resolve_dstreamer_files(path)?;
        let adapter_src = WeightSourceKind::open(&adapter_path)?;

        let file_cfg: serde_json::Value = if let Some(ref cp) = cfg_path {
            serde_json::from_str(&std::fs::read_to_string(cp)?)?
        } else {
            serde_json::json!({})
        };
        let pt_cfg = adapter_src
            .pt_metadata()
            .and_then(|m| m.get("config"))
            .cloned()
            .unwrap_or_else(|| serde_json::json!({}));

        let get_u64 = |keys: &[&str]| -> Option<u64> {
            for &k in keys {
                if let Some(v) = file_cfg.get(k).and_then(|x| x.as_u64()) {
                    return Some(v);
                }
                if let Some(v) = pt_cfg.get(k).and_then(|x| x.as_u64()) {
                    return Some(v);
                }
            }
            None
        };
        let get_str = |keys: &[&str]| -> Option<String> {
            for &k in keys {
                if let Some(v) = file_cfg.get(k).and_then(|x| x.as_str()) {
                    return Some(v.to_string());
                }
                if let Some(v) = pt_cfg.get(k).and_then(|x| x.as_str()) {
                    return Some(v.to_string());
                }
            }
            None
        };

        let names = adapter_src.tensor_names();
        let n_adapter_layers = get_u64(&["n_adapter_layers", "n_layers"])
            .map(|v| v as usize)
            .or_else(|| infer_n_adapter_layers(&names))
            .ok_or_else(|| anyhow!("cannot determine n_adapter_layers from {}", adapter_path.display()))?;

        let n_embd = target.cfg.n_embd;
        let n_kv_heads = target.cfg.n_head_kv;
        let head_dim = target.cfg.head_dim;
        let rms_eps = target.cfg.rms_eps;

        let (q0_shape, _) = adapter_src.load_bf16(&[
            "model.adapter_layers.0.q_proj.weight",
            "adapter_layers.0.q_proj.weight",
            "layers.0.q_proj.weight",
        ])?;
        let inferred_q_heads = q0_shape[0] / head_dim;
        let adapter_q_heads = get_u64(&["adapter_q_heads", "q_heads"])
            .map(|v| v as usize)
            .unwrap_or(inferred_q_heads);
        if adapter_q_heads == 0 || adapter_q_heads % n_kv_heads != 0 {
            bail!(
                "dStreamer adapter_q_heads ({adapter_q_heads}) must be a positive multiple of target kv heads ({n_kv_heads})"
            );
        }

        let (dn0_shape, _) = adapter_src.load_bf16(&[
            "model.adapter_layers.0.down_proj.weight",
            "adapter_layers.0.down_proj.weight",
            "layers.0.down_proj.weight",
        ])?;
        let adapter_mlp_rank = get_u64(&["adapter_mlp_rank", "mlp_rank"])
            .map(|v| v as usize)
            .unwrap_or(dn0_shape[1]);

        let kv_layers = target.kv_layer_indices();
        if kv_layers.is_empty() {
            bail!("target model has no GQA KV layers for dStreamer shared-KV drafting");
        }
        let raw_depth_map: Option<Vec<usize>> = file_cfg
            .get("adapter_depth_map")
            .or_else(|| file_cfg.get("depth_map"))
            .or_else(|| pt_cfg.get("adapter_depth_map"))
            .or_else(|| pt_cfg.get("depth_map"))
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect());
        let adapter_depth_map = match raw_depth_map {
            Some(dm) if dm.len() == n_adapter_layers => {
                for &li in &dm {
                    if !kv_layers.contains(&li) {
                        bail!("dStreamer depth_map references target layer {li}, which has no GQA KV cache");
                    }
                }
                dm
            }
            _ => default_depth_map_for_layers(n_adapter_layers, &kv_layers),
        };

        let env_k = std::env::var("RAD_DSTREAMER_K").ok().and_then(|s| s.parse::<usize>().ok());
        let cfg_window = get_u64(&["window_size"]).map(|v| v as usize).unwrap_or(4);
        let cfg_n_mask = get_u64(&["n_mask"]).map(|v| v as usize).unwrap_or(cfg_window);
        let n_mask = cfg_n_mask.max(2);
        let window_size = env_k.unwrap_or(cfg_window).clamp(2, n_mask);
        let attn_window = get_u64(&["attn_window"]).map(|v| v as usize).unwrap_or(0);
        let mask_id = get_u64(&["mask_id", "mask_token_id"])
            .map(|v| v as i32)
            .unwrap_or((target.cfg.vocab_size as i32) - 1);

        let use_q4 = match std::env::var("RAD_DSTREAMER_Q4").ok().as_deref() {
            Some("1") => true,
            Some("0") => false,
            _ => prefer_q4,
        };

        let mut layers = Vec::with_capacity(n_adapter_layers);
        for (i, &target_li) in adapter_depth_map.iter().enumerate() {
            let p1 = format!("model.adapter_layers.{i}");
            let p2 = format!("adapter_layers.{i}");
            let p3 = format!("layers.{i}");
            let cands = |suffix: &str| -> Vec<String> {
                vec![format!("{p1}.{suffix}"), format!("{p2}.{suffix}"), format!("{p3}.{suffix}")]
            };

            let in_c = cands("input_layernorm.weight");
            let in_refs: Vec<&str> = in_c.iter().map(|s| s.as_str()).collect();
            let (_, in_v) = adapter_src.load_f32(&in_refs)?;

            let pa_c = cands("post_attention_layernorm.weight");
            let pa_refs: Vec<&str> = pa_c.iter().map(|s| s.as_str()).collect();
            let (_, pa_v) = adapter_src.load_f32(&pa_refs)?;

            let qn_c = cands("q_norm.weight");
            let qn_refs: Vec<&str> = qn_c.iter().map(|s| s.as_str()).collect();
            let q_norm = if adapter_src.find_key(&qn_refs).is_some() {
                Some(upload_f32(&adapter_src.load_f32(&qn_refs)?.1)?)
            } else {
                None
            };

            let kn_c = cands("k_norm.weight");
            let kn_refs: Vec<&str> = kn_c.iter().map(|s| s.as_str()).collect();
            let k_norm = if adapter_src.find_key(&kn_refs).is_some() {
                Some(upload_f32(&adapter_src.load_f32(&kn_refs)?.1)?)
            } else {
                None
            };

            let load_l = |name: &str| -> Result<GpuLinear> {
                let wc = cands(&format!("{name}.weight"));
                let bc = cands(&format!("{name}.bias"));
                let wr: Vec<&str> = wc.iter().map(|s| s.as_str()).collect();
                let br: Vec<&str> = bc.iter().map(|s| s.as_str()).collect();
                load_linear_from_src(&adapter_src, &wr, &br, use_q4)
            };

            layers.push(DStreamerAdapterLayer {
                target_layer_idx: target_li,
                input_layernorm: upload_f32(&in_v)?,
                post_attn_layernorm: upload_f32(&pa_v)?,
                q_norm,
                k_norm,
                q_proj: load_l("q_proj")?,
                k_proj: load_l("k_proj")?,
                v_proj: load_l("v_proj")?,
                o_proj: load_l("o_proj")?,
                gate_up_proj: load_l("gate_up_proj")?,
                down_proj: load_l("down_proj")?,
            });
        }

        let (_, an_v) = adapter_src.load_f32(&[
            "model.adapter_norm.weight",
            "adapter_norm.weight",
            "norm.weight",
        ])?;
        let adapter_norm = upload_f32(&an_v)?;

        let mut gru_hidden_cfg = get_u64(&["gru_hidden"]).map(|v| v as usize);
        let feedback = match get_str(&["feedback"]).as_deref() {
            Some("feature") => GruFeedbackMode::Feature,
            _ => GruFeedbackMode::Token,
        };

        let gru = if let Some(ref hp) = head_path {
            let head_src = WeightSourceKind::open(hp)?;
            let w_ih = load_linear_from_src(
                &head_src,
                &["cell.weight_ih", "cell.w_ih.weight", "weight_ih"],
                &[],
                use_q4,
            )?;
            let w_hh = load_linear_from_src(
                &head_src,
                &["cell.weight_hh", "cell.w_hh.weight", "weight_hh"],
                &[],
                use_q4,
            )?;
            let (_, b_ih_v) = head_src.load_f32(&["cell.bias_ih", "cell.b_ih", "bias_ih"])?;
            let (_, b_hh_v) = head_src.load_f32(&["cell.bias_hh", "cell.b_hh", "bias_hh"])?;
            let to_logit = load_linear_from_src(
                &head_src,
                &["to_logit.weight"],
                &["to_logit.bias"],
                use_q4,
            )?;
            let gh = w_hh.n_in;
            if w_ih.n_out != 3 * gh || w_hh.n_out != 3 * gh || w_ih.n_in != 2 * n_embd {
                bail!(
                    "dStreamer GRU head shape mismatch: w_ih=({},{}) w_hh=({},{}) hidden={n_embd}",
                    w_ih.n_out,
                    w_ih.n_in,
                    w_hh.n_out,
                    w_hh.n_in
                );
            }
            if to_logit.n_out != n_embd || to_logit.n_in != gh {
                bail!(
                    "dStreamer GRU to_logit shape mismatch: ({},{}) expected ({n_embd},{gh})",
                    to_logit.n_out,
                    to_logit.n_in
                );
            }
            gru_hidden_cfg = Some(gh);
            Some(DStreamerGruHead {
                gru_hidden: gh,
                feedback,
                w_ih,
                w_hh,
                b_ih: upload_f32(&b_ih_v)?,
                b_hh: upload_f32(&b_hh_v)?,
                to_logit,
                g_a: dev_alloc(gh * 4)?,
                g_b: dev_alloc(gh * 4)?,
                gru_x: dev_alloc(2 * n_embd * 4)?,
                gru_ih: dev_alloc(3 * gh * 4)?,
                gru_hh: dev_alloc(3 * gh * 4)?,
                prev_emb: dev_alloc(n_embd * 4)?,
                resid: dev_alloc(n_embd * 4)?,
                feat_stack: dev_alloc(n_mask * n_embd * 4)?,
                d_prev_tok: dev_alloc(4)?,
                d_draft_toks: dev_alloc(n_mask * 4)?,
            })
        } else {
            None
        };

        let want_q4_head = prefer_q4
            && std::env::var("RAD_DSTREAMER_FP_HEAD").map(|v| v != "1").unwrap_or(true);
        let q4_draft_head = if want_q4_head {
            target.build_q4_draft_lm_head().ok().flatten()
        } else {
            None
        };

        let q_dim = adapter_q_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let max_k_dim = n_embd
            .max(q_dim)
            .max(adapter_mlp_rank)
            .max(2 * n_embd)
            .max(gru_hidden_cfg.unwrap_or(0));
        let xq_row_bytes = ((max_k_dim + 31) / 32) * 40;

        let cfg = DStreamerConfig {
            model: get_str(&["model"]),
            n_adapter_layers,
            adapter_q_heads,
            adapter_mlp_rank,
            adapter_depth_map,
            window_size,
            n_mask,
            attn_window,
            mask_id,
            gru_hidden: gru_hidden_cfg,
            feedback,
            step: get_u64(&["step"]),
        };

        eprintln!(
            "rad dStreamer loaded: layers={} q_heads={} kv_heads={} mlp_rank={} K={} n_mask={} gru={:?} depth_map={:?} q4_head={} draft_kv_bytes=0",
            cfg.n_adapter_layers,
            cfg.adapter_q_heads,
            n_kv_heads,
            cfg.adapter_mlp_rank,
            cfg.window_size,
            cfg.n_mask,
            cfg.gru_hidden,
            cfg.adapter_depth_map,
            q4_draft_head.is_some(),
        );

        Ok(Self {
            cfg,
            n_embd,
            n_q_heads: adapter_q_heads,
            n_kv_heads,
            head_dim,
            mlp_rank: adapter_mlp_rank,
            rms_eps,
            layers,
            adapter_norm,
            gru,
            q4_draft_head,
            d_mask_ids: dev_alloc(n_mask * 4)?,
            d_pos_ids: dev_alloc(n_mask * 4)?,
            x: dev_alloc(n_mask * n_embd * 4)?,
            x_norm: dev_alloc(n_mask * n_embd * 4)?,
            xq: dev_alloc(n_mask * xq_row_bytes.max(64))?,
            q: dev_alloc(n_mask * q_dim * 4)?,
            k: dev_alloc(n_mask * kv_dim * 4)?,
            v: dev_alloc(n_mask * kv_dim * 4)?,
            attn_out: dev_alloc(n_mask * q_dim * 4)?,
            proj_out: dev_alloc(n_mask * n_embd * 4)?,
            gate_up: dev_alloc(n_mask * 2 * adapter_mlp_rank * 4)?,
            mlp_act: dev_alloc(n_mask * adapter_mlp_rank * 4)?,
            h_out: dev_alloc(n_mask * n_embd * 4)?,
        })
    }

    pub fn has_gru_head(&self) -> bool {
        self.gru.is_some()
    }

    pub fn mode_label(&self) -> &'static str {
        if self.gru.is_some() {
            "dstreamer-gru"
        } else {
            "dstreamer"
        }
    }

    pub fn window_size(&self) -> usize {
        self.cfg.window_size
    }

    pub fn extra_kv_bytes(&self) -> usize {
        0
    }

    fn run_adapter_on_seq(&mut self, seq: usize, pending_tok: i32, target: &StandardLlm) -> Result<()> {
        let s = target.stream_handle();
        let n_mask = self.cfg.n_mask;
        let kv_len = target.seq_pos(seq);

        let mut mask_ids = vec![self.cfg.mask_id; n_mask];
        mask_ids[0] = pending_tok;
        let pos_ids: Vec<i32> = (0..n_mask).map(|i| (kv_len + i) as i32).collect();

        let mb = unsafe { std::slice::from_raw_parts(mask_ids.as_ptr() as *const u8, n_mask * 4) };
        let pb = unsafe { std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, n_mask * 4) };
        dev_copy_from(&mut self.d_mask_ids, mb, Some(s))?;
        dev_copy_from(&mut self.d_pos_ids, pb, Some(s))?;

        target.embed_tokens_into_dev_on(s, self.d_mask_ids.ptr as *const i32, self.x.ptr as *mut f32, n_mask)?;

        let h_i = self.n_embd as i32;
        let nm_i = n_mask as i32;
        let nqh_i = self.n_q_heads as i32;
        let nkvh_i = self.n_kv_heads as i32;
        let dh_i = self.head_dim as i32;
        let rank_i = self.mlp_rank as i32;

        for l in &self.layers {
            let kv = target.target_kv_view(seq, l.target_layer_idx)?;
            let eff_win = match (self.cfg.attn_window, kv.swa_window) {
                (aw, sw) if aw > 0 && sw > 0 => (aw as i32).min(sw),
                (aw, _) if aw > 0 => aw as i32,
                (_, sw) => sw,
            };

            unsafe {
                ops_ext::rad_llm_rmsnorm(
                    s,
                    self.x.ptr as *const f32,
                    l.input_layernorm.ptr as *const f32,
                    self.x_norm.ptr as *mut f32,
                    h_i,
                    nm_i,
                    self.rms_eps,
                    0.0,
                );
            }
            l.q_proj.matmul(s, self.x_norm.ptr as *const f32, self.xq.ptr, self.q.ptr as *mut f32, n_mask)?;
            l.k_proj.matmul(s, self.x_norm.ptr as *const f32, self.xq.ptr, self.k.ptr as *mut f32, n_mask)?;
            l.v_proj.matmul(s, self.x_norm.ptr as *const f32, self.xq.ptr, self.v.ptr as *mut f32, n_mask)?;

            let qn_ptr = l.q_norm.as_ref().map_or(std::ptr::null(), |b| b.ptr as *const f32);
            let kn_ptr = l.k_norm.as_ref().map_or(std::ptr::null(), |b| b.ptr as *const f32);
            unsafe {
                ops_ext::rad_llm_qk_norm_rope_kv(
                    s,
                    self.q.ptr as *mut f32,
                    self.k.ptr as *mut f32,
                    self.v.ptr as *const f32,
                    qn_ptr,
                    kn_ptr,
                    self.k.ptr as *mut u16,
                    self.v.ptr as *mut u16,
                    self.d_pos_ids.ptr as *const i32,
                    self.d_pos_ids.ptr as *const i32,
                    nm_i,
                    nqh_i,
                    nkvh_i,
                    dh_i,
                    kv.rope_dim,
                    kv.max_ctx as i32,
                    kv.rope_theta,
                    self.rms_eps,
                    kv.rope_neox,
                    0.0,
                    0,
                );
                let attn_rc = if kv.kv_tq_bits > 0 {
                    ops_ext::rad_dstreamer_attn_tq(
                        s,
                        self.q.ptr as *const f32,
                        self.k.ptr as *const f32,
                        self.v.ptr as *const f32,
                        kv.k_ptr as *const u32,
                        kv.v_ptr as *const u32,
                        self.attn_out.ptr as *mut f32,
                        kv.kv_len as i32,
                        nm_i,
                        nqh_i,
                        nkvh_i,
                        dh_i,
                        kv.max_ctx as i32,
                        eff_win,
                        kv.kv_tq_bits,
                    )
                } else {
                    ops_ext::rad_dstreamer_attn_f16(
                        s,
                        self.q.ptr as *const f32,
                        self.k.ptr as *const f32,
                        self.v.ptr as *const f32,
                        kv.k_ptr as *const u16,
                        kv.v_ptr as *const u16,
                        self.attn_out.ptr as *mut f32,
                        kv.kv_len as i32,
                        nm_i,
                        nqh_i,
                        nkvh_i,
                        dh_i,
                        kv.max_ctx as i32,
                        eff_win,
                    )
                };
                if attn_rc != 0 {
                    bail!("dStreamer shared-KV attention kernel failed rc={attn_rc}");
                }
            }

            l.o_proj.matmul(s, self.attn_out.ptr as *const f32, self.xq.ptr, self.proj_out.ptr as *mut f32, n_mask)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, self.x.ptr as *mut f32, self.proj_out.ptr as *const f32, h_i, nm_i);
                ops_ext::rad_llm_rmsnorm(
                    s,
                    self.x.ptr as *const f32,
                    l.post_attn_layernorm.ptr as *const f32,
                    self.x_norm.ptr as *mut f32,
                    h_i,
                    nm_i,
                    self.rms_eps,
                    0.0,
                );
            }
            l.gate_up_proj.matmul(s, self.x_norm.ptr as *const f32, self.xq.ptr, self.gate_up.ptr as *mut f32, n_mask)?;
            unsafe {
                ops_ext::rad_dstreamer_swiglu_split(s, self.gate_up.ptr as *const f32, self.mlp_act.ptr as *mut f32, nm_i, rank_i);
            }
            l.down_proj.matmul(s, self.mlp_act.ptr as *const f32, self.xq.ptr, self.proj_out.ptr as *mut f32, n_mask)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, self.x.ptr as *mut f32, self.proj_out.ptr as *const f32, h_i, nm_i);
            }
        }

        unsafe {
            ops_ext::rad_llm_rmsnorm(
                s,
                self.x.ptr as *const f32,
                self.adapter_norm.ptr as *const f32,
                self.h_out.ptr as *mut f32,
                h_i,
                nm_i,
                self.rms_eps,
                0.0,
            );
        }
        Ok(())
    }

    pub fn run_adapter_features_host(
        &mut self,
        seq: usize,
        pending_tok: i32,
        target: &StandardLlm,
    ) -> Result<Vec<f32>> {
        self.run_adapter_on_seq(seq, pending_tok, target)?;
        target.sync_stream();
        let mut out = vec![0.0f32; self.cfg.n_mask * self.n_embd];
        let raw = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 4) };
        dev_copy_to_host(&self.h_out, raw)?;
        Ok(out)
    }

    pub fn draft_chain_seq(
        &mut self,
        seq: usize,
        pending_tok: i32,
        target: &mut StandardLlm,
        max_k: Option<usize>,
    ) -> Result<Vec<i32>> {
        let eff_k = max_k.unwrap_or(self.cfg.window_size).clamp(1, self.cfg.n_mask);
        if eff_k <= 1 {
            return Ok(vec![pending_tok]);
        }
        let n_spec = eff_k - 1;
        self.run_adapter_on_seq(seq, pending_tok, target)?;
        let s = target.stream_handle();
        let h_dim = self.n_embd;

        if self.gru.is_none() {
            let slot_ptr = unsafe { (self.h_out.ptr as *const f32).add(h_dim) };
            let tail = if let Some(ref q4h) = self.q4_draft_head {
                target.lm_head_sample_with_q4(q4h, slot_ptr, n_spec, None)?
            } else {
                target.lm_head_sample_dev(slot_ptr, n_spec, None)?
            };
            let mut chain = Vec::with_capacity(eff_k);
            chain.push(pending_tok);
            chain.extend_from_slice(&tail);
            return Ok(chain);
        }

        let gru = self.gru.as_mut().unwrap();
        let gh = gru.gru_hidden;
        let zeros = vec![0u8; gh * 4];
        dev_copy_from(&mut gru.g_a, &zeros, Some(s))?;
        dev_copy_from(&mut gru.d_prev_tok, &pending_tok.to_le_bytes(), Some(s))?;

        match gru.feedback {
            GruFeedbackMode::Token => {
                dev_copy_from(&mut gru.d_draft_toks, &pending_tok.to_le_bytes(), Some(s))?;
                let mut cur_is_a = true;
                for i in 0..n_spec {
                    let slot_i = unsafe { (self.h_out.ptr as *const f32).add((1 + i) * h_dim) };
                    target.embed_tokens_into_dev_on(s, gru.d_prev_tok.ptr as *const i32, gru.prev_emb.ptr as *mut f32, 1)?;
                    unsafe {
                        ops_ext::rad_dstreamer_concat_f32(
                            s,
                            slot_i,
                            gru.prev_emb.ptr as *const f32,
                            gru.gru_x.ptr as *mut f32,
                            1,
                            h_dim as i32,
                            h_dim as i32,
                        );
                    }
                    let (g_in_ptr, g_out_ptr) = if cur_is_a {
                        (gru.g_a.ptr as *const f32, gru.g_b.ptr as *mut f32)
                    } else {
                        (gru.g_b.ptr as *const f32, gru.g_a.ptr as *mut f32)
                    };
                    gru.w_ih.matmul(s, gru.gru_x.ptr as *const f32, self.xq.ptr, gru.gru_ih.ptr as *mut f32, 1)?;
                    gru.w_hh.matmul(s, g_in_ptr, self.xq.ptr, gru.gru_hh.ptr as *mut f32, 1)?;
                    unsafe {
                        ops_ext::rad_dstreamer_gru_step(
                            s,
                            gru.gru_ih.ptr as *const f32,
                            gru.gru_hh.ptr as *const f32,
                            gru.b_ih.ptr as *const f32,
                            gru.b_hh.ptr as *const f32,
                            g_in_ptr,
                            g_out_ptr,
                            1,
                            gh as i32,
                        );
                    }
                    cur_is_a = !cur_is_a;
                    let g_cur_ptr = g_out_ptr as *const f32;
                    gru.to_logit.matmul(s, g_cur_ptr, self.xq.ptr, gru.resid.ptr as *mut f32, 1)?;
                    unsafe {
                        ops_ext::rad_llm_res_add_batch(s, gru.resid.ptr as *mut f32, slot_i, h_dim as i32, 1);
                    }
                    target.lm_head_sample_into_dev(
                        self.q4_draft_head.as_ref(),
                        gru.resid.ptr as *const f32,
                        None,
                        gru.d_prev_tok.ptr as *mut i32,
                        None,
                        None,
                    )?;
                    unsafe {
                        let dst = (gru.d_draft_toks.ptr as *mut i32).add(1 + i) as *mut core::ffi::c_void;
                        rad_hip::hipMemcpyAsync(
                            dst,
                            gru.d_prev_tok.ptr,
                            4,
                            rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                            s,
                        );
                    }
                }
                target.sync_stream();
                let mut chain = vec![0i32; eff_k];
                let raw = unsafe { std::slice::from_raw_parts_mut(chain.as_mut_ptr() as *mut u8, eff_k * 4) };
                dev_copy_to_host(&gru.d_draft_toks, raw)?;
                Ok(chain)
            }
            GruFeedbackMode::Feature => {
                target.embed_tokens_into_dev_on(s, gru.d_prev_tok.ptr as *const i32, gru.prev_emb.ptr as *mut f32, 1)?;
                let mut cur_is_a = true;
                for i in 0..n_spec {
                    let slot_i = unsafe { (self.h_out.ptr as *const f32).add((1 + i) * h_dim) };
                    let prev_ptr = if i == 0 {
                        gru.prev_emb.ptr as *const f32
                    } else {
                        unsafe { (gru.feat_stack.ptr as *const f32).add((i - 1) * h_dim) }
                    };
                    unsafe {
                        ops_ext::rad_dstreamer_concat_f32(
                            s,
                            slot_i,
                            prev_ptr,
                            gru.gru_x.ptr as *mut f32,
                            1,
                            h_dim as i32,
                            h_dim as i32,
                        );
                    }
                    let (g_in_ptr, g_out_ptr) = if cur_is_a {
                        (gru.g_a.ptr as *const f32, gru.g_b.ptr as *mut f32)
                    } else {
                        (gru.g_b.ptr as *const f32, gru.g_a.ptr as *mut f32)
                    };
                    gru.w_ih.matmul(s, gru.gru_x.ptr as *const f32, self.xq.ptr, gru.gru_ih.ptr as *mut f32, 1)?;
                    gru.w_hh.matmul(s, g_in_ptr, self.xq.ptr, gru.gru_hh.ptr as *mut f32, 1)?;
                    unsafe {
                        ops_ext::rad_dstreamer_gru_step(
                            s,
                            gru.gru_ih.ptr as *const f32,
                            gru.gru_hh.ptr as *const f32,
                            gru.b_ih.ptr as *const f32,
                            gru.b_hh.ptr as *const f32,
                            g_in_ptr,
                            g_out_ptr,
                            1,
                            gh as i32,
                        );
                    }
                    cur_is_a = !cur_is_a;
                    let feat_i = unsafe { (gru.feat_stack.ptr as *mut f32).add(i * h_dim) };
                    gru.to_logit.matmul(s, g_out_ptr as *const f32, self.xq.ptr, feat_i, 1)?;
                    unsafe {
                        ops_ext::rad_llm_res_add_batch(s, feat_i, slot_i, h_dim as i32, 1);
                    }
                }
                let tail = if let Some(ref q4h) = self.q4_draft_head {
                    target.lm_head_sample_with_q4(q4h, gru.feat_stack.ptr as *const f32, n_spec, None)?
                } else {
                    target.lm_head_sample_dev(gru.feat_stack.ptr as *const f32, n_spec, None)?
                };
                let mut chain = Vec::with_capacity(eff_k);
                chain.push(pending_tok);
                chain.extend_from_slice(&tail);
                Ok(chain)
            }
        }
    }

    pub fn draft_multi(
        &mut self,
        seqs: &[usize],
        anchor_toks: &[i32],
        target: &mut StandardLlm,
        max_k: usize,
    ) -> Result<Vec<Vec<i32>>> {
        if seqs.len() != anchor_toks.len() {
            bail!("dStreamer draft_multi length mismatch");
        }
        let mut chains = Vec::with_capacity(seqs.len());
        for (&sq, &tok) in seqs.iter().zip(anchor_toks.iter()) {
            let avail = target.slot_max_ctx(sq).saturating_sub(target.seq_pos(sq) + 2).max(1);
            let k = max_k.min(self.cfg.n_mask).min(avail).max(1);
            chains.push(self.draft_chain_seq(sq, tok, target, Some(k))?);
        }
        Ok(chains)
    }

    pub fn verify_and_commit_single(
        &mut self,
        target: &mut StandardLlm,
        pending_tok: i32,
        sample_cfg: Option<(f32, i32, f32, f32, u64)>,
        max_k: Option<usize>,
    ) -> Result<DStreamerVerifyResult> {
        let avail = target.max_ctx.saturating_sub(target.pos + 1);
        let eff_k = max_k.unwrap_or(self.cfg.window_size).min(self.cfg.n_mask).min(avail).max(1);
        let chain = self.draft_chain_seq(0, pending_tok, target, Some(eff_k))?;
        let k = chain.len();
        let parents: Vec<i32> = (0..k).map(|i| i as i32 - 1).collect();
        let depths: Vec<i32> = (0..k).map(|i| i as i32).collect();
        let anc: Vec<u64> = (0..k).map(|i| if i >= 63 { u64::MAX } else { (1u64 << (i + 1)) - 1 }).collect();

        let preds = target.verify_ubtree_sampled(&chain, &parents, &depths, &anc, &[], sample_cfg)?;
        let (n_emit, next_pending) = verify_accept_chain_greedy(&chain, &preds);
        let path: Vec<i32> = (0..n_emit).map(|i| i as i32).collect();
        target.commit_ubtree_async(&path)?;
        target.sync_stream();
        Ok(DStreamerVerifyResult {
            accepted_tokens: chain[..n_emit].to_vec(),
            next_pending,
            drafted: k,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pt_loader::{f32_to_bf16_scalar, write_safetensors_bf16, PtArchive};
    use crate::safetensors::SafetensorsFile;

    #[test]
    fn test_default_depth_map_pure_and_hybrid() {
        let qwen3_layers: Vec<usize> = (0..36).collect();
        assert_eq!(default_depth_map_for_layers(8, &qwen3_layers), vec![0, 4, 8, 12, 16, 20, 24, 28]);
        assert_eq!(default_depth_map_for_layers(4, &qwen3_layers), vec![0, 9, 18, 27]);
        let hybrid_kv = vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39];
        assert_eq!(default_depth_map_for_layers(4, &hybrid_kv), vec![3, 11, 19, 27]);
    }

    #[test]
    fn test_verify_accept_chain_lossless() {
        assert_eq!(verify_accept_chain_greedy(&[10, 20, 30, 40], &[20, 30, 40, 50]), (4, 50));
        assert_eq!(verify_accept_chain_greedy(&[10, 20, 30, 40], &[20, 99, 40, 50]), (2, 99));
        assert_eq!(verify_accept_chain_greedy(&[10, 20, 30, 40], &[77, 30, 40, 50]), (1, 77));
        assert_eq!(verify_accept_chain_greedy(&[10], &[42]), (1, 42));
    }

    #[test]
    fn test_safetensors_bf16_roundtrip() {
        let tmp = std::env::temp_dir().join(format!("rad_ds_st_{}.safetensors", std::process::id()));
        let vals = vec![1.0f32, -2.5, 0.25, 3.75, 0.0, -0.125];
        write_safetensors_bf16(&tmp, &[("w", &[2, 3], &vals)]).unwrap();
        let st = SafetensorsFile::open(&tmp).unwrap();
        let (info, bytes) = st.tensor_bytes("w").unwrap();
        assert_eq!(info.dtype, "BF16");
        assert_eq!(info.shape, vec![2, 3]);
        assert_eq!(bytes.len(), 12);
        for (i, &v) in vals.iter().enumerate() {
            let bits = (u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]) as u32) << 16;
            let got = f32::from_bits(bits);
            assert!((got - v).abs() < 1e-2, "idx {i}: got {got} expected {v}");
        }
        let _ = std::fs::remove_file(&tmp);
    }

    fn build_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cd = Vec::new();
        for &(name, data) in entries {
            let local_off = out.len() as u32;
            let nb = name.as_bytes();
            let sz = data.len() as u32;
            out.extend_from_slice(&[0x50, 0x4b, 0x03, 0x04]);
            out.extend_from_slice(&20u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&sz.to_le_bytes());
            out.extend_from_slice(&sz.to_le_bytes());
            out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(nb);
            out.extend_from_slice(data);

            cd.extend_from_slice(&[0x50, 0x4b, 0x01, 0x02]);
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&sz.to_le_bytes());
            cd.extend_from_slice(&sz.to_le_bytes());
            cd.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&local_off.to_le_bytes());
            cd.extend_from_slice(nb);
        }
        let cd_off = out.len() as u32;
        let cd_sz = cd.len() as u32;
        out.extend_from_slice(&cd);
        out.extend_from_slice(&[0x50, 0x4b, 0x05, 0x06]);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&cd_sz.to_le_bytes());
        out.extend_from_slice(&cd_off.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    #[test]
    fn test_pt_archive_pickle_v2_loader() {
        let mut pkl: Vec<u8> = Vec::new();
        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.push(b'X');
            buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        pkl.extend_from_slice(&[0x80, 0x02, b'}', b'(']);
        push_str(&mut pkl, "model.adapter_norm.weight");
        pkl.extend_from_slice(b"ctorch._utils\n_rebuild_tensor_v2\n");
        pkl.push(b'(');
        pkl.push(b'(');
        push_str(&mut pkl, "storage");
        pkl.extend_from_slice(b"ctorch\nBFloat16Storage\n");
        push_str(&mut pkl, "0");
        push_str(&mut pkl, "cpu");
        pkl.extend_from_slice(&[b'K', 4, b't', b'Q']);
        pkl.extend_from_slice(&[b'K', 0]);
        pkl.extend_from_slice(&[b'K', 4, 0x85]);
        pkl.extend_from_slice(&[b'K', 1, 0x85]);
        pkl.push(0x89);
        pkl.extend_from_slice(b"ccollections\nOrderedDict\n)R");
        pkl.extend_from_slice(&[b't', b'R', b'u', b'.']);

        let vals = [1.5f32, -0.5, 2.0, 0.25];
        let mut raw = Vec::new();
        for &v in &vals {
            raw.extend_from_slice(&f32_to_bf16_scalar(v).to_le_bytes());
        }
        let zip_bytes = build_stored_zip(&[
            ("adapter/data.pkl", &pkl),
            ("adapter/data/0", &raw),
        ]);
        let tmp = std::env::temp_dir().join(format!("rad_ds_pt_{}.pt", std::process::id()));
        std::fs::write(&tmp, &zip_bytes).unwrap();
        let arch = PtArchive::open(&tmp).unwrap();
        let (shape, got) = arch.load_f32("model.adapter_norm.weight").unwrap();
        assert_eq!(shape, vec![4]);
        for (a, b) in vals.iter().zip(got.iter()) {
            assert!((a - b).abs() < 1e-3, "got {b} expected {a}");
        }
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_gru_swiglu_concat_and_shared_kv_attn_kernels() {
        let g = 4usize;
        let ih = vec![0.1f32, -0.2, 0.3, 0.4, 0.5, -0.1, 0.2, -0.3, 0.2, 0.1, -0.4, 0.6];
        let hh = vec![-0.1f32, 0.3, -0.2, 0.1, -0.2, 0.4, -0.1, 0.2, 0.3, -0.2, 0.1, -0.5];
        let b_ih = vec![0.05f32; 3 * g];
        let b_hh = vec![-0.02f32; 3 * g];
        let g_in = vec![0.25f32, -0.5, 0.75, -0.1];

        let d_ih = upload_f32(&ih).unwrap();
        let d_hh = upload_f32(&hh).unwrap();
        let d_bih = upload_f32(&b_ih).unwrap();
        let d_bhh = upload_f32(&b_hh).unwrap();
        let d_gin = upload_f32(&g_in).unwrap();
        let d_gout = dev_alloc(g * 4).unwrap();
        unsafe {
            assert_eq!(
                ops_ext::rad_dstreamer_gru_step(
                    std::ptr::null_mut(),
                    d_ih.ptr as *const f32,
                    d_hh.ptr as *const f32,
                    d_bih.ptr as *const f32,
                    d_bhh.ptr as *const f32,
                    d_gin.ptr as *const f32,
                    d_gout.ptr as *mut f32,
                    1,
                    g as i32,
                ),
                0
            );
            rad_hip::hipStreamSynchronize(std::ptr::null_mut());
        }
        let mut gout = vec![0.0f32; g];
        let raw = unsafe { std::slice::from_raw_parts_mut(gout.as_mut_ptr() as *mut u8, g * 4) };
        dev_copy_to_host(&d_gout, raw).unwrap();
        for j in 0..g {
            let r = 1.0 / (1.0 + (-(ih[j] + b_ih[j] + hh[j] + b_hh[j])).exp());
            let z = 1.0 / (1.0 + (-(ih[g + j] + b_ih[g + j] + hh[g + j] + b_hh[g + j])).exp());
            let n = (ih[2 * g + j] + b_ih[2 * g + j] + r * (hh[2 * g + j] + b_hh[2 * g + j])).tanh();
            let expected = (1.0 - z) * n + z * g_in[j];
            assert!((gout[j] - expected).abs() < 1e-4, "gru[{j}]: got {} exp {}", gout[j], expected);
        }

        let gu = vec![1.0f32, -1.0, 2.0, 3.0, 0.5, -2.0];
        let d_gu = upload_f32(&gu).unwrap();
        let d_sw = dev_alloc(3 * 4).unwrap();
        unsafe {
            assert_eq!(
                ops_ext::rad_dstreamer_swiglu_split(
                    std::ptr::null_mut(),
                    d_gu.ptr as *const f32,
                    d_sw.ptr as *mut f32,
                    1,
                    3,
                ),
                0
            );
            rad_hip::hipStreamSynchronize(std::ptr::null_mut());
        }
        let mut sw = vec![0.0f32; 3];
        let sw_raw = unsafe { std::slice::from_raw_parts_mut(sw.as_mut_ptr() as *mut u8, 3 * 4) };
        dev_copy_to_host(&d_sw, sw_raw).unwrap();
        for j in 0..3 {
            let gv = gu[j];
            let exp = (gv / (1.0 + (-gv).exp())) * gu[3 + j];
            assert!((sw[j] - exp).abs() < 1e-4);
        }

        let a = vec![1.0f32, 2.0];
        let b = vec![3.0f32, 4.0, 5.0];
        let d_a = upload_f32(&a).unwrap();
        let d_b = upload_f32(&b).unwrap();
        let d_c = dev_alloc(5 * 4).unwrap();
        unsafe {
            assert_eq!(
                ops_ext::rad_dstreamer_concat_f32(
                    std::ptr::null_mut(),
                    d_a.ptr as *const f32,
                    d_b.ptr as *const f32,
                    d_c.ptr as *mut f32,
                    1,
                    2,
                    3,
                ),
                0
            );
            rad_hip::hipStreamSynchronize(std::ptr::null_mut());
        }
        let mut cat = vec![0.0f32; 5];
        let c_raw = unsafe { std::slice::from_raw_parts_mut(cat.as_mut_ptr() as *mut u8, 5 * 4) };
        dev_copy_to_host(&d_c, c_raw).unwrap();
        assert_eq!(cat, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    }

    fn f32_to_f16_bits(v: f32) -> u16 {
        let b = v.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let exp = ((b >> 23) & 0xFF) as i32 - 127 + 15;
        let frac = (b >> 13) & 0x03FF;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7C00
        } else {
            sign | ((exp as u16) << 10) | (frac as u16)
        }
    }

    #[test]
    fn test_shared_kv_bidirectional_attn_f16() {
        let kv_len = 5usize;
        let blk_len = 3usize;
        let n_head = 4usize;
        let n_head_kv = 2usize;
        let dh = 8usize;
        let max_ctx = 8usize;
        let group = n_head / n_head_kv;
        let scale = 1.0f32 / (dh as f32).sqrt();

        let mut q = vec![0.0f32; blk_len * n_head * dh];
        let mut k_blk = vec![0.0f32; blk_len * n_head_kv * dh];
        let mut v_blk = vec![0.0f32; blk_len * n_head_kv * dh];
        let mut k_cache_f16 = vec![0u16; n_head_kv * max_ctx * dh];
        let mut v_cache_f16 = vec![0u16; n_head_kv * max_ctx * dh];

        for i in 0..q.len() {
            q[i] = ((i as f32 * 0.13).sin()) * 0.5;
        }
        for i in 0..k_blk.len() {
            k_blk[i] = ((i as f32 * 0.17).cos()) * 0.5;
            v_blk[i] = ((i as f32 * 0.23).sin()) * 0.7;
        }
        for pos in 0..kv_len {
            for kh in 0..n_head_kv {
                for d in 0..dh {
                    let idx = (pos * n_head_kv + kh) * dh + d;
                    k_cache_f16[idx] = f32_to_f16_bits(((idx as f32 * 0.19).sin()) * 0.6);
                    v_cache_f16[idx] = f32_to_f16_bits(((idx as f32 * 0.29).cos()) * 0.8);
                }
            }
        }

        let d_q = upload_f32(&q).unwrap();
        let d_kb = upload_f32(&k_blk).unwrap();
        let d_vb = upload_f32(&v_blk).unwrap();
        let kc_bytes = unsafe { std::slice::from_raw_parts(k_cache_f16.as_ptr() as *const u8, k_cache_f16.len() * 2) };
        let vc_bytes = unsafe { std::slice::from_raw_parts(v_cache_f16.as_ptr() as *const u8, v_cache_f16.len() * 2) };
        let d_kc = upload_bytes(kc_bytes).unwrap();
        let d_vc = upload_bytes(vc_bytes).unwrap();
        let d_out = dev_alloc(q.len() * 4).unwrap();

        for attn_window in [0i32, 3i32] {
            unsafe {
                assert_eq!(
                    ops_ext::rad_dstreamer_attn_f16(
                        std::ptr::null_mut(),
                        d_q.ptr as *const f32,
                        d_kb.ptr as *const f32,
                        d_vb.ptr as *const f32,
                        d_kc.ptr as *const u16,
                        d_vc.ptr as *const u16,
                        d_out.ptr as *mut f32,
                        kv_len as i32,
                        blk_len as i32,
                        n_head as i32,
                        n_head_kv as i32,
                        dh as i32,
                        max_ctx as i32,
                        attn_window,
                    ),
                    0
                );
                rad_hip::hipStreamSynchronize(std::ptr::null_mut());
            }
            let mut got = vec![0.0f32; q.len()];
            let raw = unsafe { std::slice::from_raw_parts_mut(got.as_mut_ptr() as *mut u8, got.len() * 4) };
            dev_copy_to_host(&d_out, raw).unwrap();

            let lo = if attn_window > 0 && kv_len > attn_window as usize {
                kv_len - attn_window as usize
            } else {
                0
            };
            for t in 0..blk_len {
                for h in 0..n_head {
                    let kh = h / group;
                    let qh = &q[((t * n_head + h) * dh)..((t * n_head + h + 1) * dh)];
                    let mut scores = Vec::new();
                    let mut vs: Vec<Vec<f32>> = Vec::new();
                    for pos in lo..kv_len {
                        let base = (pos * n_head_kv + kh) * dh;
                        let mut dot = 0.0f32;
                        let mut vv = vec![0.0f32; dh];
                        for d in 0..dh {
                            let kv = crate::pt_loader::f16_to_f32_scalar(k_cache_f16[base + d]);
                            dot += qh[d] * kv;
                            vv[d] = crate::pt_loader::f16_to_f32_scalar(v_cache_f16[base + d]);
                        }
                        scores.push(dot * scale);
                        vs.push(vv);
                    }
                    for j in 0..blk_len {
                        let base = (j * n_head_kv + kh) * dh;
                        let mut dot = 0.0f32;
                        for d in 0..dh {
                            dot += qh[d] * k_blk[base + d];
                        }
                        scores.push(dot * scale);
                        vs.push(v_blk[base..base + dh].to_vec());
                    }
                    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
                    let sum: f32 = exps.iter().sum();
                    for d in 0..dh {
                        let mut exp_v = 0.0f32;
                        for (w, vv) in exps.iter().zip(vs.iter()) {
                            exp_v += (w / sum) * vv[d];
                        }
                        let got_v = got[(t * n_head + h) * dh + d];
                        assert!(
                            (got_v - exp_v).abs() < 2e-3,
                            "win={attn_window} t={t} h={h} d={d}: got {got_v} exp {exp_v}"
                        );
                    }
                }
            }
        }
    }
}
