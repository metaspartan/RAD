use crate::model::{DevWeight, InklingEngine, WeightType};
use crate::ops;
use crate::safetensors::SafetensorsFile;
use anyhow::{anyhow, Result};
use rad_hip::{CapturedGraph, DevBuf, HipError, HipStream};
use std::collections::HashMap;
use std::path::Path;

fn he(e: HipError) -> anyhow::Error {
    anyhow!("hip error rc={e}")
}

fn load_st_bf16_raw(st: &SafetensorsFile, name: &str) -> Result<DevBuf> {
    let (_, bytes) = st.tensor_bytes(name)?;
    let mut b = DevBuf::new(bytes.len()).map_err(he)?;
    b.copy_from(bytes, None).map_err(he)?;
    Ok(b)
}

fn load_st_f32(st: &SafetensorsFile, name: &str) -> Result<DevBuf> {
    let (t, bytes) = st.tensor_bytes(name)?;
    let n: usize = t.shape.iter().product();
    let mut src = DevBuf::new(bytes.len()).map_err(he)?;
    src.copy_from(bytes, None).map_err(he)?;
    let dst = DevBuf::new(n * 4).map_err(he)?;
    unsafe {
        ops::rad_bf16_to_f32(std::ptr::null_mut(), src.ptr as *const u16, dst.ptr as *mut f32, n);
        rad_hip::hipStreamSynchronize(std::ptr::null_mut());
    }
    drop(src);
    Ok(dst)
}

fn load_st_linear_q8(st: &SafetensorsFile, name: &str) -> Result<DevWeight> {
    let (t, bytes) = st.tensor_bytes(name)?;
    if t.shape.len() != 2 {
        return Err(anyhow!("expected 2D tensor for {name}, got {:?}", t.shape));
    }
    let n = t.shape[0];
    let k = t.shape[1];
    let nblk = k / 32;
    let rbytes = nblk * 32 + ((nblk * 2 + 15) & !15);
    let mut src = DevBuf::new(bytes.len()).map_err(he)?;
    src.copy_from(bytes, None).map_err(he)?;
    let dst = DevBuf::new(n * rbytes).map_err(he)?;
    unsafe {
        ops::rad_bf16_to_q8_soa(std::ptr::null_mut(), src.ptr as *const u16, dst.ptr as *mut u8, n, nblk as i32);
        rad_hip::hipStreamSynchronize(std::ptr::null_mut());
    }
    drop(src);
    Ok(DevWeight { buf: dst, ty: WeightType::Q8_0Soa, n: n as i32, k: k as i32 })
}

fn load_st_linear(st: &SafetensorsFile, name: &str, to_q4: bool) -> Result<DevWeight> {
    let (t, bytes) = st.tensor_bytes(name)?;
    if t.shape.len() != 2 {
        return Err(anyhow!("expected 2D tensor for {name}, got {:?}", t.shape));
    }
    let n = t.shape[0];
    let k = t.shape[1];
    let mut src = DevBuf::new(bytes.len()).map_err(he)?;
    src.copy_from(bytes, None).map_err(he)?;
    if !to_q4 {
        return Ok(DevWeight { buf: src, ty: WeightType::Bf16, n: n as i32, k: k as i32 });
    }
    let nblk = k / 32;
    let rbytes = nblk * 16 + ((nblk * 2 + 15) & !15);
    let dst = DevBuf::new(n * rbytes).map_err(he)?;
    unsafe {
        ops::rad_bf16_to_q4_0(std::ptr::null_mut(), src.ptr as *const u16, dst.ptr as *mut u8, n, nblk as i32);
        rad_hip::hipStreamSynchronize(std::ptr::null_mut());
    }
    drop(src);
    Ok(DevWeight { buf: dst, ty: WeightType::Q4_0, n: n as i32, k: k as i32 })
}

struct DFlash2Layer {
    max_ctx: usize,
    input_norm: DevBuf,
    attn_conv_base: DevBuf,
    attn_conv_proj: DevWeight,
    wq: DevWeight,
    wk: DevWeight,
    wv: DevWeight,
    wo: DevWeight,
    q_norm: DevBuf,
    k_norm: DevBuf,
    post_attn_norm: DevBuf,
    mlp_conv_base: DevBuf,
    mlp_conv_proj: DevWeight,
    gate_proj: DevWeight,
    up_proj: DevWeight,
    down_proj: DevWeight,
    k_cache: DevBuf,
    v_cache: DevBuf,
}

struct DFlash2Checkpoint {
    ctx_len: i32,
    k_caches: Vec<DevBuf>,
    v_caches: Vec<DevBuf>,
}

pub struct DFlash2Drafter {
    pub n_layers: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub dh: usize,
    pub n_ff: usize,
    pub block_size: usize,
    pub swa_window: usize,
    pub conv_group_size: usize,
    pub mask_token_id: i32,
    pub selector_rank: usize,
    pub final_softcap: f32,
    pub freq_base: f32,
    pub eps: f32,
    pub max_seqs: usize,
    pub ctx_len: i32,
    pub seq_ctx_len: Vec<i32>,
    fc: DevWeight,
    hidden_norm: DevBuf,
    output_norm: DevBuf,
    sel_hidden_proj: DevWeight,
    sel_pred_cb: DevBuf,
    sel_succ_cb: DevBuf,
    layers: Vec<DFlash2Layer>,
    ctx_proj: DevBuf,
    ctx_normed: DevBuf,
    ctx_k: DevBuf,
    ctx_v: DevBuf,
    inj_feats: DevBuf,
    inj_proj: DevBuf,
    inj_normed: DevBuf,
    inj_k: DevBuf,
    inj_v: DevBuf,
    inj_xq: DevBuf,
    d_mask_tok: DevBuf,
    mask_embd: DevBuf,
    x: DevBuf,
    x_norm: DevBuf,
    x_conv: DevBuf,
    dyn_buf: DevBuf,
    xq: DevBuf,
    q: DevBuf,
    k: DevBuf,
    v: DevBuf,
    attn_out: DevBuf,
    o_out: DevBuf,
    gate: DevBuf,
    up: DevBuf,
    ffn_out: DevBuf,
    hidden: DevBuf,
    h_pred: DevBuf,
    h_proj: DevBuf,
    logits: DevBuf,
    cand_ids: DevBuf,
    cand_vals: DevBuf,
    d_draft_toks: DevBuf,
    d_best_b: DevBuf,
    h_best_b_pinned: rad_hip::PinnedBuf,
    evict_alpha: f32,
    d_pos: DevBuf,
    d_inj_pos0: DevBuf,
    d_inj_tok_idx: DevBuf,
    d_inj_seq: DevBuf,
    d_inj_pos: DevBuf,
    d_ctx_len: DevBuf,
    d_seq_ids: DevBuf,
    d_anchors: DevBuf,
    anchors_emb: DevBuf,
    stream: HipStream,
    draft_graph: Option<(usize, CapturedGraph)>,
    seq_draft_graphs: HashMap<(usize, usize), CapturedGraph>,
    multi_draft_graphs: HashMap<(usize, usize), CapturedGraph>,
    multi_draft_hits: HashMap<(usize, usize), u32>,
    mask_embd_ready: bool,
    inject_graphs: HashMap<(usize, usize, usize), CapturedGraph>,
    prompt_ckpts: Vec<Option<DFlash2Checkpoint>>,
    tree_b: usize,
    tree_alpha: f32,
    d_tree_toks: DevBuf,
    d_tree_parent: DevBuf,
    d_tree_depth: DevBuf,
    d_tree_anc: DevBuf,
    d_tree_path: DevBuf,
    tree_draft_graphs: HashMap<(usize, usize), CapturedGraph>,
    tree_inject_graphs: HashMap<(usize, usize, usize), CapturedGraph>,
}

unsafe impl Send for DFlash2Drafter {}

impl DFlash2Drafter {
    pub fn load(path: &Path, max_ctx: usize) -> Result<Self> {
        Self::load_multi(path, max_ctx, 1)
    }

    pub fn load_multi(path: &Path, max_ctx: usize, max_seqs: usize) -> Result<Self> {
        let max_seqs = max_seqs.max(1);
        let (st_path, cfg_path) = if path.is_dir() {
            (path.join("model.safetensors"), path.join("config.json"))
        } else {
            (path.to_path_buf(), path.parent().unwrap_or_else(|| Path::new(".")).join("config.json"))
        };
        let st = SafetensorsFile::open(&st_path)?;
        let cfg_val: serde_json::Value = if cfg_path.exists() {
            serde_json::from_str(&std::fs::read_to_string(&cfg_path)?)?
        } else {
            serde_json::json!({})
        };
        let df = &cfg_val["dflash_config"];
        #[cfg(target_os = "macos")]
        let has_nax = unsafe { ops::rad_mtl_has_nax() != 0 };
        #[cfg(not(target_os = "macos"))]
        let has_nax = false;
        let (q4_attn, q4_mlp) = match std::env::var("RAD_DFLASH2_Q4").ok().as_deref() {
            Some("0") => (false, false),
            Some("1") => (true, true),
            Some("mlp") => (false, true),
            _ => if has_nax { (false, true) } else { (true, true) },
        };
        let n_layers = cfg_val["num_hidden_layers"].as_u64().unwrap_or(5) as usize;
        let n_embd = cfg_val["hidden_size"].as_u64().unwrap_or(2304) as usize;
        let n_head = cfg_val["num_attention_heads"].as_u64().unwrap_or(32) as usize;
        let n_head_kv = cfg_val["num_key_value_heads"].as_u64().unwrap_or(8) as usize;
        let dh = cfg_val["head_dim"].as_u64().unwrap_or(128) as usize;
        let n_ff = cfg_val["intermediate_size"].as_u64().unwrap_or(6912) as usize;
        let block_size = df["block_size"].as_u64().unwrap_or(8) as usize;
        let swa_window = cfg_val["sliding_window"].as_u64().unwrap_or(2048) as usize;
        let conv_group_size = df["conv_group_size"].as_u64().unwrap_or(16) as usize;
        let mask_token_id = df["mask_token_id"].as_i64().unwrap_or(200056) as i32;
        let selector_rank = df["selector_rank"].as_u64().unwrap_or(256) as usize;
        let final_softcap = df["final_logit_softcapping"].as_f64().unwrap_or(30.0) as f32;
        let freq_base = cfg_val["rope_parameters"]["rope_theta"].as_f64().unwrap_or(10000.0) as f32;
        let eps = cfg_val["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32;

        let l_ctx = (swa_window + 16).min(max_ctx);
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let p = |s: &str| format!("layers.{i}.{s}");
            let kv_bytes = max_seqs * n_head_kv * l_ctx * dh * 2;
            let mut k_cache = DevBuf::new(kv_bytes).map_err(he)?;
            let mut v_cache = DevBuf::new(kv_bytes).map_err(he)?;
            k_cache.zero().map_err(he)?;
            v_cache.zero().map_err(he)?;
            layers.push(DFlash2Layer {
                max_ctx: l_ctx,
                input_norm: load_st_f32(&st, &p("input_layernorm.weight"))?,
                attn_conv_base: load_st_f32(&st, &p("attention_conv.base_kernel"))?,
                attn_conv_proj: if has_nax { load_st_linear(&st, &p("attention_conv.kernel_projection.weight"), false)? } else { load_st_linear_q8(&st, &p("attention_conv.kernel_projection.weight"))? },
                wq: load_st_linear(&st, &p("self_attn.q_proj.weight"), q4_attn)?,
                wk: load_st_linear(&st, &p("self_attn.k_proj.weight"), q4_attn)?,
                wv: load_st_linear(&st, &p("self_attn.v_proj.weight"), q4_attn)?,
                wo: load_st_linear(&st, &p("self_attn.o_proj.weight"), q4_attn)?,
                q_norm: load_st_f32(&st, &p("self_attn.q_norm.weight"))?,
                k_norm: load_st_f32(&st, &p("self_attn.k_norm.weight"))?,
                post_attn_norm: load_st_f32(&st, &p("post_attention_layernorm.weight"))?,
                mlp_conv_base: load_st_f32(&st, &p("mlp_conv.base_kernel"))?,
                mlp_conv_proj: if has_nax { load_st_linear(&st, &p("mlp_conv.kernel_projection.weight"), false)? } else { load_st_linear_q8(&st, &p("mlp_conv.kernel_projection.weight"))? },
                gate_proj: load_st_linear(&st, &p("mlp.gate_proj.weight"), q4_mlp)?,
                up_proj: load_st_linear(&st, &p("mlp.up_proj.weight"), q4_mlp)?,
                down_proj: load_st_linear(&st, &p("mlp.down_proj.weight"), q4_mlp)?,
                k_cache,
                v_cache,
            });
        }

        let kmax = block_size;
        let q_dim = n_head * dh;
        let kv_dim = n_head_kv * dh;
        let n_groups = n_embd / conv_group_size;
        let dyn_dim = 4 * n_groups;
        let max_k_dim = n_ff.max(q_dim).max(4 * n_embd);

        let mut d_mask_tok = DevBuf::new(4).map_err(he)?;
        d_mask_tok.copy_from(&mask_token_id.to_le_bytes(), None).map_err(he)?;

        extern "C" {
            fn hipStreamCreate(s: *mut HipStream) -> i32;
        }
        let mut stream: HipStream = std::ptr::null_mut();
        unsafe { hipStreamCreate(&mut stream) };

        Ok(Self {
            n_layers,
            n_embd,
            n_head,
            n_head_kv,
            dh,
            n_ff,
            block_size,
            swa_window,
            conv_group_size,
            mask_token_id,
            selector_rank,
            final_softcap,
            freq_base,
            eps,
            max_seqs,
            ctx_len: 0,
            seq_ctx_len: vec![0; max_seqs],
            fc: load_st_linear(&st, "fc.weight", q4_attn)?,
            hidden_norm: load_st_f32(&st, "hidden_norm.weight")?,
            output_norm: load_st_f32(&st, "norm.weight")?,
            sel_hidden_proj: if has_nax { load_st_linear(&st, "candidate_selector.hidden_projection.weight", false)? } else { load_st_linear_q8(&st, "candidate_selector.hidden_projection.weight")? },
            sel_pred_cb: load_st_bf16_raw(&st, "candidate_selector.predecessor_codebook")?,
            sel_succ_cb: load_st_bf16_raw(&st, "candidate_selector.successor_codebook")?,
            layers,
            ctx_proj: DevBuf::new(n_embd * 4).map_err(he)?,
            ctx_normed: DevBuf::new(n_embd * 4).map_err(he)?,
            ctx_k: DevBuf::new(kv_dim * 4).map_err(he)?,
            ctx_v: DevBuf::new(kv_dim * 4).map_err(he)?,
            inj_feats: DevBuf::new(256 * 4 * n_embd * 4).map_err(he)?,
            inj_proj: DevBuf::new(256 * n_embd * 4).map_err(he)?,
            inj_normed: DevBuf::new(256 * n_embd * 4).map_err(he)?,
            inj_k: DevBuf::new(256 * kv_dim * 4).map_err(he)?,
            inj_v: DevBuf::new(256 * kv_dim * 4).map_err(he)?,
            inj_xq: DevBuf::new(256 * (4 * n_embd / 32) * 40).map_err(he)?,
            d_mask_tok,
            mask_embd: DevBuf::new(n_embd * 4).map_err(he)?,
            x: DevBuf::new(max_seqs * kmax * n_embd * 4).map_err(he)?,
            x_norm: DevBuf::new(max_seqs * kmax * n_embd * 4).map_err(he)?,
            x_conv: DevBuf::new(max_seqs * kmax * n_embd * 4).map_err(he)?,
            dyn_buf: DevBuf::new(max_seqs * kmax * dyn_dim * 4).map_err(he)?,
            xq: DevBuf::new(max_seqs * kmax * (max_k_dim / 32) * 40).map_err(he)?,
            q: DevBuf::new(max_seqs * kmax * q_dim * 4).map_err(he)?,
            k: DevBuf::new(max_seqs * kmax * kv_dim * 4).map_err(he)?,
            v: DevBuf::new(max_seqs * kmax * kv_dim * 4).map_err(he)?,
            attn_out: DevBuf::new(max_seqs * kmax * q_dim * 4).map_err(he)?,
            o_out: DevBuf::new(max_seqs * kmax * n_embd * 4).map_err(he)?,
            gate: DevBuf::new(max_seqs * kmax * n_ff * 4).map_err(he)?,
            up: DevBuf::new(max_seqs * kmax * n_ff * 4).map_err(he)?,
            ffn_out: DevBuf::new(max_seqs * kmax * n_embd * 4).map_err(he)?,
            hidden: DevBuf::new(max_seqs * kmax * n_embd * 4).map_err(he)?,
            h_pred: DevBuf::new(max_seqs * (kmax - 1) * n_embd * 4).map_err(he)?,
            h_proj: DevBuf::new(max_seqs * (kmax - 1) * selector_rank * 4).map_err(he)?,
            logits: DevBuf::new(max_seqs * (kmax - 1) * 201024 * 4).map_err(he)?,
            cand_ids: DevBuf::new(max_seqs * (kmax - 1) * 16 * 4).map_err(he)?,
            cand_vals: DevBuf::new(max_seqs * (kmax - 1) * 16 * 4).map_err(he)?,
            d_draft_toks: DevBuf::new(max_seqs * kmax * 4).map_err(he)?,
            d_best_b: DevBuf::new(16).map_err(he)?,
            h_best_b_pinned: rad_hip::PinnedBuf::new(64).map_err(he)?,
            evict_alpha: std::env::var("RAD_EVICT_ALPHA")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(if cfg!(target_os = "macos") { 0.0f32 } else { 0.88f32 }),
            d_pos: DevBuf::new(max_seqs * 4).map_err(he)?,
            d_inj_pos0: DevBuf::new(4).map_err(he)?,
            d_inj_tok_idx: DevBuf::new(256 * 4).map_err(he)?,
            d_inj_seq: DevBuf::new(256 * 4).map_err(he)?,
            d_inj_pos: DevBuf::new(256 * 4).map_err(he)?,
            d_ctx_len: DevBuf::new(max_seqs * 4).map_err(he)?,
            d_seq_ids: DevBuf::new(max_seqs * 4).map_err(he)?,
            d_anchors: DevBuf::new(max_seqs * 4).map_err(he)?,
            anchors_emb: DevBuf::new(max_seqs * n_embd * 4).map_err(he)?,
            stream,
            draft_graph: None,
            seq_draft_graphs: HashMap::new(),
            multi_draft_graphs: HashMap::new(),
            multi_draft_hits: HashMap::new(),
            mask_embd_ready: false,
            inject_graphs: HashMap::new(),
            prompt_ckpts: (0..max_seqs).map(|_| None).collect(),
            tree_b: std::env::var("RAD_TREE_B")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(if cfg!(target_os = "macos") { 16usize } else { 0usize }),
            tree_alpha: std::env::var("RAD_TREE_ALPHA")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.0f32),
            d_tree_toks: DevBuf::new(128).map_err(he)?,
            d_tree_parent: DevBuf::new(128).map_err(he)?,
            d_tree_depth: DevBuf::new(128).map_err(he)?,
            d_tree_anc: DevBuf::new(128).map_err(he)?,
            d_tree_path: DevBuf::new(128).map_err(he)?,
            tree_draft_graphs: HashMap::new(),
            tree_inject_graphs: HashMap::new(),
        })
    }

    pub fn reset(&mut self) {
        self.ctx_len = 0;
        self.seq_ctx_len[0] = 0;
    }

    pub fn reset_seq(&mut self, seq: usize) {
        self.seq_ctx_len[seq] = 0;
        if seq == 0 {
            self.ctx_len = 0;
        }
    }

    unsafe fn gemm_w(&self, s: HipStream, w: &DevWeight, x_f32: *const f32, xq: *const core::ffi::c_void, y: *mut f32, n: i32, k: i32, b: i32) {
        match w.ty {
            WeightType::Q4_0 if b >= 12 => {
                ops::rad_gemm_q4_0_wmma(s, w.buf.ptr as *const u8, xq, y, n, k, b);
            }
            WeightType::Q4_0 => {
                ops::rad_gemm_q4_0_sudot4(s, w.buf.ptr as *const u8, xq, y, n, k, b);
            }
            WeightType::Bf16 => {
                ops::rad_gemm_bf16(s, w.buf.ptr as *const u16, x_f32, y, n, k, b);
            }
            WeightType::Q8_0Soa => {
                ops::rad_gemm_q8_soa_sudot4(s, w.buf.ptr as *const u8, xq, y, n, k, b);
            }
            _ => {
                ops::rad_gemm_q8_0_sudot4(s, w.buf.ptr as *const u8, xq, y, n, k, b);
            }
        }
    }

    pub fn inject_target_feats_seq(&mut self, seq: usize, feats_ptr: *const f32, pos: i32) -> Result<()> {
        self.inject_target_feats_seq_async(seq, feats_ptr, pos)?;
        unsafe { rad_hip::hipStreamSynchronize(self.stream); }
        Ok(())
    }

    pub fn inject_target_feats_seq_async(&mut self, seq: usize, feats_ptr: *const f32, pos: i32) -> Result<()> {
        let e = self.n_embd as i32;
        let kv_dim = (self.n_head_kv * self.dh) as i32;
        self.d_pos.copy_from(&pos.to_le_bytes(), Some(self.stream)).map_err(he)?;
        unsafe {
            if self.fc.ty == WeightType::Q4_0 {
                ops::rad_quantize_q8_1(self.stream, feats_ptr, self.xq.ptr, 4 * e, 1);
                ops::rad_gemm_q4_0_sudot4(self.stream, self.fc.buf.ptr as *const u8, self.xq.ptr, self.ctx_proj.ptr as *mut f32, e, 4 * e, 1);
            } else {
                ops::rad_gemv_bf16(self.stream, self.fc.buf.ptr as *const u16, feats_ptr, self.ctx_proj.ptr as *mut f32, e, 4 * e);
            }
            ops::rad_rmsnorm(self.stream, self.ctx_proj.ptr as *const f32, self.hidden_norm.ptr as *const f32, self.ctx_normed.ptr as *mut f32, e, self.eps);
            if self.layers[0].wk.ty == WeightType::Q4_0 {
                ops::rad_quantize_q8_1(self.stream, self.ctx_normed.ptr as *const f32, self.xq.ptr, e, 1);
            }
            for l in &self.layers {
                let kv_off = seq * self.n_head_kv * l.max_ctx * self.dh;
                self.gemm_w(self.stream, &l.wk, self.ctx_normed.ptr as *const f32, self.xq.ptr, self.ctx_k.ptr as *mut f32, kv_dim, e, 1);
                self.gemm_w(self.stream, &l.wv, self.ctx_normed.ptr as *const f32, self.xq.ptr, self.ctx_v.ptr as *mut f32, kv_dim, e, 1);
                ops::rad_dspark_rope_norm_ctx(
                    self.stream,
                    self.ctx_k.ptr as *const f32,
                    self.ctx_v.ptr as *const f32,
                    l.k_norm.ptr as *const f32,
                    (l.k_cache.ptr as *mut u16).add(kv_off),
                    (l.v_cache.ptr as *mut u16).add(kv_off),
                    self.d_pos.ptr as *const i32,
                    l.max_ctx as i32,
                    self.n_head_kv as i32,
                    self.dh as i32,
                    self.freq_base,
                    1,
                );
            }
        }
        self.seq_ctx_len[seq] = pos + 1;
        if seq == 0 {
            self.ctx_len = pos + 1;
        }
        Ok(())
    }

    pub fn stream(&self) -> HipStream {
        self.stream
    }

    pub fn sync(&self) {
        unsafe { rad_hip::hipStreamSynchronize(self.stream); }
    }

    pub fn advance_ctx_len_seq(&mut self, seq: usize, new_ctx_len: i32) {
        self.seq_ctx_len[seq] = new_ctx_len;
        if seq == 0 {
            self.ctx_len = new_ctx_len;
        }
    }

    unsafe fn enqueue_inject_chunk_dpos(&self, s: HipStream, seq: usize, bsc_feats: *const f32, max_batch: usize, n_tok: usize) {
        let e = self.n_embd as i32;
        let kv_dim = (self.n_head_kv * self.dh) as i32;
        let ci = n_tok as i32;
        ops::rad_gather_dspark_feats_batch(s, bsc_feats, self.inj_feats.ptr as *mut f32, 0, max_batch as i32, e, ci);
        if self.fc.ty == WeightType::Q4_0 {
            ops::rad_quantize_q8_1(s, self.inj_feats.ptr as *const f32, self.inj_xq.ptr, 4 * e, ci);
        }
        self.gemm_w(s, &self.fc, self.inj_feats.ptr as *const f32, self.inj_xq.ptr, self.inj_proj.ptr as *mut f32, e, 4 * e, ci);
        if self.layers[0].wk.ty == WeightType::Q4_0 {
            ops::rad_dflash2_rmsnorm_q8(s, self.inj_proj.ptr as *const f32, self.hidden_norm.ptr as *const f32, self.inj_normed.ptr as *mut f32, self.inj_xq.ptr, e, ci, self.eps);
        } else {
            ops::rad_rmsnorm_batch(s, self.inj_proj.ptr as *const f32, self.hidden_norm.ptr as *const f32, self.inj_normed.ptr as *mut f32, e, ci, self.eps);
        }
        for l in &self.layers {
            let kv_off = seq * self.n_head_kv * l.max_ctx * self.dh;
            if l.wk.ty == WeightType::Q4_0 && l.wv.ty == WeightType::Q4_0 && n_tok <= 8 {
                ops::rad_dflash2_kv_q4(s, l.wk.buf.ptr as *const u8, l.wv.buf.ptr as *const u8, self.inj_xq.ptr, self.inj_k.ptr as *mut f32, self.inj_v.ptr as *mut f32, kv_dim, e, ci);
            } else {
                self.gemm_w(s, &l.wk, self.inj_normed.ptr as *const f32, self.inj_xq.ptr, self.inj_k.ptr as *mut f32, kv_dim, e, ci);
                self.gemm_w(s, &l.wv, self.inj_normed.ptr as *const f32, self.inj_xq.ptr, self.inj_v.ptr as *mut f32, kv_dim, e, ci);
            }
            ops::rad_dflash2_rope_norm_ctx_batch_dpos(
                s,
                self.inj_k.ptr as *const f32,
                self.inj_v.ptr as *const f32,
                l.k_norm.ptr as *const f32,
                (l.k_cache.ptr as *mut u16).add(kv_off),
                (l.v_cache.ptr as *mut u16).add(kv_off),
                self.d_inj_pos0.ptr as *const i32,
                l.max_ctx as i32,
                self.n_head_kv as i32,
                self.dh as i32,
                self.freq_base,
                1,
                ci,
            );
        }
    }

    pub fn inject_target_feats_batch_seq_async(&mut self, seq: usize, bsc_feats: *const f32, max_batch: usize, start_tok: usize, pos0: i32, n_tok: usize) -> Result<()> {
        if n_tok == 0 {
            return Ok(());
        }
        if start_tok == 0 && n_tok <= 8 {
            let key = (seq, n_tok, bsc_feats as usize);
            if !self.inject_graphs.contains_key(&key) {
                let g = unsafe { CapturedGraph::capture(|s| self.enqueue_inject_chunk_dpos(s, seq, bsc_feats, max_batch, n_tok)) }.map_err(he)?;
                self.inject_graphs.insert(key, g);
            }
            self.d_inj_pos0.copy_from(&pos0.to_le_bytes(), Some(self.stream)).map_err(he)?;
            let g = self.inject_graphs.get(&key).unwrap();
            g.launch_on(self.stream).map_err(he)?;
            self.seq_ctx_len[seq] = pos0 + n_tok as i32;
            if seq == 0 {
                self.ctx_len = pos0 + n_tok as i32;
            }
            return Ok(());
        }
        let e = self.n_embd as i32;
        let kv_dim = (self.n_head_kv * self.dh) as i32;
        let mut off = 0usize;
        while off < n_tok {
            let chunk = (n_tok - off).min(256);
            let ci = chunk as i32;
            unsafe {
                ops::rad_gather_dspark_feats_batch(
                    self.stream,
                    bsc_feats,
                    self.inj_feats.ptr as *mut f32,
                    (start_tok + off) as i32,
                    max_batch as i32,
                    e,
                    ci,
                );
                if self.fc.ty == WeightType::Q4_0 {
                    ops::rad_quantize_q8_1(self.stream, self.inj_feats.ptr as *const f32, self.inj_xq.ptr, 4 * e, ci);
                }
                self.gemm_w(self.stream, &self.fc, self.inj_feats.ptr as *const f32, self.inj_xq.ptr, self.inj_proj.ptr as *mut f32, e, 4 * e, ci);
                if self.layers[0].wk.ty == WeightType::Q4_0 {
                    ops::rad_dflash2_rmsnorm_q8(self.stream, self.inj_proj.ptr as *const f32, self.hidden_norm.ptr as *const f32, self.inj_normed.ptr as *mut f32, self.inj_xq.ptr, e, ci, self.eps);
                } else {
                    ops::rad_rmsnorm_batch(self.stream, self.inj_proj.ptr as *const f32, self.hidden_norm.ptr as *const f32, self.inj_normed.ptr as *mut f32, e, ci, self.eps);
                }
                for l in &self.layers {
                    let kv_off = seq * self.n_head_kv * l.max_ctx * self.dh;
                    self.gemm_w(self.stream, &l.wk, self.inj_normed.ptr as *const f32, self.inj_xq.ptr, self.inj_k.ptr as *mut f32, kv_dim, e, ci);
                    self.gemm_w(self.stream, &l.wv, self.inj_normed.ptr as *const f32, self.inj_xq.ptr, self.inj_v.ptr as *mut f32, kv_dim, e, ci);
                    ops::rad_dflash2_rope_norm_ctx_batch(
                        self.stream,
                        self.inj_k.ptr as *const f32,
                        self.inj_v.ptr as *const f32,
                        l.k_norm.ptr as *const f32,
                        (l.k_cache.ptr as *mut u16).add(kv_off),
                        (l.v_cache.ptr as *mut u16).add(kv_off),
                        pos0 + off as i32,
                        l.max_ctx as i32,
                        self.n_head_kv as i32,
                        self.dh as i32,
                        self.freq_base,
                        1,
                        ci,
                    );
                }
            }
            off += chunk;
        }
        self.seq_ctx_len[seq] = pos0 + n_tok as i32;
        if seq == 0 {
            self.ctx_len = pos0 + n_tok as i32;
        }
        Ok(())
    }

    pub fn inject_target_feats_batch_seq(&mut self, seq: usize, bsc_feats: *const f32, max_batch: usize, start_tok: usize, pos0: i32, n_tok: usize) -> Result<()> {
        self.inject_target_feats_batch_seq_async(seq, bsc_feats, max_batch, start_tok, pos0, n_tok)?;
        unsafe { rad_hip::hipStreamSynchronize(self.stream); }
        Ok(())
    }

    pub fn inject_target_feats_multi_spans_async(
        &mut self,
        bsc_feats: *const f32,
        max_batch: usize,
        spans: &[(usize, usize, i32, usize)],
    ) -> Result<()> {
        let mut tok_idx: Vec<i32> = Vec::with_capacity(spans.iter().map(|s| s.3).sum());
        let mut dst_seq: Vec<i32> = Vec::with_capacity(tok_idx.capacity());
        let mut dst_pos: Vec<i32> = Vec::with_capacity(tok_idx.capacity());
        for &(su_usize, src_start, p0, cnt) in spans {
            if su_usize >= self.max_seqs || cnt == 0 {
                continue;
            }
            let su = su_usize as i32;
            for j in 0..cnt {
                tok_idx.push((src_start + j) as i32);
                dst_seq.push(su);
                dst_pos.push(p0 + j as i32);
            }
            self.seq_ctx_len[su_usize] = p0 + cnt as i32;
            if su_usize == 0 {
                self.ctx_len = p0 + cnt as i32;
            }
        }
        self.enqueue_inject_multi_lists(bsc_feats, max_batch, &tok_idx, &dst_seq, &dst_pos)
    }

    pub fn inject_target_feats_multi_async(
        &mut self,
        seq_ids: &[i32],
        bsc_feats: *const f32,
        max_batch: usize,
        k_stride: usize,
        pos_before: &[i32],
        emits: &[usize],
    ) -> Result<()> {
        let mut tok_idx: Vec<i32> = Vec::with_capacity(emits.iter().sum());
        let mut dst_seq: Vec<i32> = Vec::with_capacity(tok_idx.capacity());
        let mut dst_pos: Vec<i32> = Vec::with_capacity(tok_idx.capacity());
        for (u, (&su, (&p0, &em))) in seq_ids.iter().zip(pos_before.iter().zip(emits.iter())).enumerate() {
            let su_usize = su as usize;
            if su_usize >= self.max_seqs || em == 0 {
                continue;
            }
            for j in 0..em {
                tok_idx.push((u * k_stride + j) as i32);
                dst_seq.push(su);
                dst_pos.push(p0 + j as i32);
            }
            self.seq_ctx_len[su_usize] = p0 + em as i32;
            if su_usize == 0 {
                self.ctx_len = p0 + em as i32;
            }
        }
        self.enqueue_inject_multi_lists(bsc_feats, max_batch, &tok_idx, &dst_seq, &dst_pos)
    }

    fn enqueue_inject_multi_lists(
        &mut self,
        bsc_feats: *const f32,
        max_batch: usize,
        tok_idx: &[i32],
        dst_seq: &[i32],
        dst_pos: &[i32],
    ) -> Result<()> {
        let n_tot = tok_idx.len();
        if n_tot == 0 {
            return Ok(());
        }
        let e = self.n_embd as i32;
        let kv_dim = (self.n_head_kv * self.dh) as i32;
        let mut off = 0usize;
        while off < n_tot {
            let chunk = (n_tot - off).min(256);
            let ci = chunk as i32;
            let ti_b = unsafe { std::slice::from_raw_parts(tok_idx.as_ptr().add(off) as *const u8, chunk * 4) };
            let sq_b = unsafe { std::slice::from_raw_parts(dst_seq.as_ptr().add(off) as *const u8, chunk * 4) };
            let ps_b = unsafe { std::slice::from_raw_parts(dst_pos.as_ptr().add(off) as *const u8, chunk * 4) };
            #[cfg(target_os = "macos")]
            let used_idle = if unsafe { ops::rad_mtl_stream_idle(self.stream) != 0 } {
                unsafe {
                    std::ptr::copy_nonoverlapping(ti_b.as_ptr(), self.d_inj_tok_idx.ptr as *mut u8, chunk * 4);
                    std::ptr::copy_nonoverlapping(sq_b.as_ptr(), self.d_inj_seq.ptr as *mut u8, chunk * 4);
                    std::ptr::copy_nonoverlapping(ps_b.as_ptr(), self.d_inj_pos.ptr as *mut u8, chunk * 4);
                }
                true
            } else {
                false
            };
            #[cfg(not(target_os = "macos"))]
            let used_idle = false;
            if !used_idle {
                self.d_inj_tok_idx.copy_from(ti_b, Some(self.stream)).map_err(he)?;
                self.d_inj_seq.copy_from(sq_b, Some(self.stream)).map_err(he)?;
                self.d_inj_pos.copy_from(ps_b, Some(self.stream)).map_err(he)?;
            }
            unsafe {
                ops::rad_gather_dspark_feats_tree(self.stream, bsc_feats, self.inj_feats.ptr as *mut f32, self.d_inj_tok_idx.ptr as *const i32, max_batch as i32, e, ci);
                if self.fc.ty == WeightType::Q4_0 {
                    ops::rad_quantize_q8_1(self.stream, self.inj_feats.ptr as *const f32, self.inj_xq.ptr, 4 * e, ci);
                }
                self.gemm_w(self.stream, &self.fc, self.inj_feats.ptr as *const f32, self.inj_xq.ptr, self.inj_proj.ptr as *mut f32, e, 4 * e, ci);
                if self.layers[0].wk.ty == WeightType::Q4_0 {
                    ops::rad_dflash2_rmsnorm_q8(self.stream, self.inj_proj.ptr as *const f32, self.hidden_norm.ptr as *const f32, self.inj_normed.ptr as *mut f32, self.inj_xq.ptr, e, ci, self.eps);
                } else {
                    ops::rad_rmsnorm_batch(self.stream, self.inj_proj.ptr as *const f32, self.hidden_norm.ptr as *const f32, self.inj_normed.ptr as *mut f32, e, ci, self.eps);
                }
                for l in &self.layers {
                    if l.wk.ty == WeightType::Q4_0 && l.wv.ty == WeightType::Q4_0 && chunk <= 8 {
                        ops::rad_dflash2_kv_q4(self.stream, l.wk.buf.ptr as *const u8, l.wv.buf.ptr as *const u8, self.inj_xq.ptr, self.inj_k.ptr as *mut f32, self.inj_v.ptr as *mut f32, kv_dim, e, ci);
                    } else {
                        self.gemm_w(self.stream, &l.wk, self.inj_normed.ptr as *const f32, self.inj_xq.ptr, self.inj_k.ptr as *mut f32, kv_dim, e, ci);
                        self.gemm_w(self.stream, &l.wv, self.inj_normed.ptr as *const f32, self.inj_xq.ptr, self.inj_v.ptr as *mut f32, kv_dim, e, ci);
                    }
                    ops::rad_dflash2_rope_norm_ctx_multi(
                        self.stream,
                        self.inj_k.ptr as *const f32,
                        self.inj_v.ptr as *const f32,
                        l.k_norm.ptr as *const f32,
                        l.k_cache.ptr as *mut u16,
                        l.v_cache.ptr as *mut u16,
                        self.d_inj_seq.ptr as *const i32,
                        self.d_inj_pos.ptr as *const i32,
                        l.max_ctx as i32,
                        self.n_head_kv as i32,
                        self.dh as i32,
                        self.freq_base,
                        1,
                        ci,
                    );
                }
            }
            off += chunk;
        }
        Ok(())
    }

    pub fn inject_target_feats(&mut self, feats_ptr: *const f32, pos: i32) -> Result<()> {
        self.inject_target_feats_seq(0, feats_ptr, pos)
    }

    unsafe fn enqueue_backbone(&self, s: HipStream, n_users: usize, k_len: usize, single_seq: Option<usize>) {
        let e = self.n_embd as i32;
        let q_dim = (self.n_head * self.dh) as i32;
        let kv_dim = (self.n_head_kv * self.dh) as i32;
        let dyn_dim = (4 * (self.n_embd / self.conv_group_size)) as i32;
        let ki = k_len as i32;
        let nu = n_users as i32;
        let tot_b = (n_users * k_len) as i32;
        let gs = self.conv_group_size as i32;

        #[cfg(target_os = "macos")]
        let nax_bf16 = ops::rad_mtl_has_nax() != 0 && self.layers[0].wq.ty == WeightType::Bf16 && tot_b >= 2;
        #[cfg(not(target_os = "macos"))]
        let nax_bf16 = false;

        for l in &self.layers {
            if l.attn_conv_proj.ty != WeightType::Bf16 {
                ops::rad_dflash2_rmsnorm_q8(s, self.x.ptr as *const f32, l.input_norm.ptr as *const f32, self.x_norm.ptr as *mut f32, self.xq.ptr, e, tot_b, self.eps);
            } else {
                ops::rad_rmsnorm_batch(s, self.x.ptr as *const f32, l.input_norm.ptr as *const f32, self.x_norm.ptr as *mut f32, e, tot_b, self.eps);
            }
            self.gemm_w(s, &l.attn_conv_proj, self.x_norm.ptr as *const f32, self.xq.ptr, self.dyn_buf.ptr as *mut f32, dyn_dim, e, tot_b);
            if l.wq.ty == WeightType::Q4_0 || nax_bf16 {
                ops::rad_dflash2_conv_q8(s, self.x_norm.ptr as *const f32, self.dyn_buf.ptr as *const f32, l.attn_conv_base.ptr as *const f32, self.xq.ptr, e, ki, gs, 0, tot_b);
            } else {
                ops::rad_dflash2_conv(s, self.x_norm.ptr as *const f32, self.dyn_buf.ptr as *const f32, l.attn_conv_base.ptr as *const f32, self.x_conv.ptr as *mut f32, e, ki, gs, 0, tot_b);
            }
            #[cfg(target_os = "macos")]
            if nax_bf16 {
                ops::rad_dflash2_qkv_bf16(s, l.wq.buf.ptr as *const u16, l.wk.buf.ptr as *const u16, l.wv.buf.ptr as *const u16, self.xq.ptr, self.q.ptr as *mut f32, self.k.ptr as *mut f32, self.v.ptr as *mut f32, e, q_dim, kv_dim, tot_b);
            } else if l.wq.ty == WeightType::Q4_0 && (tot_b == 4 || tot_b == 6 || tot_b == 8) {
                ops::rad_dflash2_qkv_q4(s, l.wq.buf.ptr as *const u8, l.wk.buf.ptr as *const u8, l.wv.buf.ptr as *const u8, self.xq.ptr, self.q.ptr as *mut f32, self.k.ptr as *mut f32, self.v.ptr as *mut f32, e, q_dim, kv_dim, tot_b);
            } else {
                self.gemm_w(s, &l.wq, self.x_conv.ptr as *const f32, self.xq.ptr, self.q.ptr as *mut f32, q_dim, e, tot_b);
                self.gemm_w(s, &l.wk, self.x_conv.ptr as *const f32, self.xq.ptr, self.k.ptr as *mut f32, kv_dim, e, tot_b);
                self.gemm_w(s, &l.wv, self.x_conv.ptr as *const f32, self.xq.ptr, self.v.ptr as *mut f32, kv_dim, e, tot_b);
            }
            #[cfg(not(target_os = "macos"))]
            if l.wq.ty == WeightType::Q4_0 && (tot_b == 4 || tot_b == 6 || tot_b == 8) {
                ops::rad_dflash2_qkv_q4(s, l.wq.buf.ptr as *const u8, l.wk.buf.ptr as *const u8, l.wv.buf.ptr as *const u8, self.xq.ptr, self.q.ptr as *mut f32, self.k.ptr as *mut f32, self.v.ptr as *mut f32, e, q_dim, kv_dim, tot_b);
            } else {
                self.gemm_w(s, &l.wq, self.x_conv.ptr as *const f32, self.xq.ptr, self.q.ptr as *mut f32, q_dim, e, tot_b);
                self.gemm_w(s, &l.wk, self.x_conv.ptr as *const f32, self.xq.ptr, self.k.ptr as *mut f32, kv_dim, e, tot_b);
                self.gemm_w(s, &l.wv, self.x_conv.ptr as *const f32, self.xq.ptr, self.v.ptr as *mut f32, kv_dim, e, tot_b);
            }

            if let Some(seq) = single_seq {
                ops::rad_dspark_rope_norm_qk(
                    s,
                    self.q.ptr as *mut f32,
                    self.k.ptr as *mut f32,
                    l.q_norm.ptr as *const f32,
                    l.k_norm.ptr as *const f32,
                    self.d_pos.ptr as *const i32,
                    ki,
                    self.n_head as i32,
                    self.n_head_kv as i32,
                    self.dh as i32,
                    self.freq_base,
                );
                let kv_off = seq * self.n_head_kv * l.max_ctx * self.dh;
                if (l.wo.ty == WeightType::Q4_0 || nax_bf16) && self.dh == 128 && k_len <= 8 && self.n_head == 4 * self.n_head_kv && self.n_head <= 32 {
                    ops::rad_dspark_attn_wmma_q8(
                        s,
                        self.q.ptr as *const f32,
                        self.k.ptr as *const f32,
                        self.v.ptr as *const f32,
                        (l.k_cache.ptr as *const u16).add(kv_off),
                        (l.v_cache.ptr as *const u16).add(kv_off),
                        self.d_pos.ptr as *const i32,
                        self.xq.ptr,
                        ki,
                        self.n_head as i32,
                        self.n_head_kv as i32,
                        self.dh as i32,
                        self.swa_window as i32,
                        1,
                        l.max_ctx as i32,
                    );
                } else if l.wo.ty == WeightType::Q4_0 && self.dh == 128 && k_len <= 8 && self.n_head <= 32 {
                    ops::rad_dspark_attn_q8(
                        s,
                        self.q.ptr as *const f32,
                        self.k.ptr as *const f32,
                        self.v.ptr as *const f32,
                        (l.k_cache.ptr as *const u16).add(kv_off),
                        (l.v_cache.ptr as *const u16).add(kv_off),
                        self.d_pos.ptr as *const i32,
                        self.xq.ptr,
                        ki,
                        self.n_head as i32,
                        self.n_head_kv as i32,
                        self.dh as i32,
                        self.swa_window as i32,
                        1,
                        l.max_ctx as i32,
                    );
                } else {
                    ops::rad_dspark_attn(
                        s,
                        self.q.ptr as *const f32,
                        self.k.ptr as *const f32,
                        self.v.ptr as *const f32,
                        (l.k_cache.ptr as *const u16).add(kv_off),
                        (l.v_cache.ptr as *const u16).add(kv_off),
                        self.d_pos.ptr as *const i32,
                        self.attn_out.ptr as *mut f32,
                        ki,
                        self.n_head as i32,
                        self.n_head_kv as i32,
                        self.dh as i32,
                        self.swa_window as i32,
                        1,
                        l.max_ctx as i32,
                    );
                    if l.wo.ty == WeightType::Q4_0 {
                        ops::rad_quantize_q8_1(s, self.attn_out.ptr as *const f32, self.xq.ptr, q_dim, tot_b);
                    }
                }
            } else {
                ops::rad_dspark_rope_norm_qk_multi(
                    s,
                    self.q.ptr as *mut f32,
                    self.k.ptr as *mut f32,
                    l.q_norm.ptr as *const f32,
                    l.k_norm.ptr as *const f32,
                    self.d_pos.ptr as *const i32,
                    nu,
                    ki,
                    self.n_head as i32,
                    self.n_head_kv as i32,
                    self.dh as i32,
                    self.freq_base,
                );
                let used_multi_q8 = if (l.wo.ty == WeightType::Q4_0 || (nax_bf16 && k_len <= 8))
                    && self.dh == 128
                    && k_len <= 8
                    && self.n_head == 4 * self.n_head_kv
                {
                    ops::rad_dspark_attn_multi_q8(
                        s,
                        self.q.ptr as *const f32,
                        self.k.ptr as *const f32,
                        self.v.ptr as *const f32,
                        l.k_cache.ptr as *const u16,
                        l.v_cache.ptr as *const u16,
                        self.d_seq_ids.ptr as *const i32,
                        self.d_ctx_len.ptr as *const i32,
                        self.xq.ptr,
                        nu,
                        ki,
                        self.n_head as i32,
                        self.n_head_kv as i32,
                        self.dh as i32,
                        self.swa_window as i32,
                        1,
                        l.max_ctx as i32,
                    );
                    true
                } else {
                    false
                };
                if !used_multi_q8 {
                    ops::rad_dspark_attn_multi(
                        s,
                        self.q.ptr as *const f32,
                        self.k.ptr as *const f32,
                        self.v.ptr as *const f32,
                        l.k_cache.ptr as *const u16,
                        l.v_cache.ptr as *const u16,
                        self.d_seq_ids.ptr as *const i32,
                        self.d_ctx_len.ptr as *const i32,
                        self.attn_out.ptr as *mut f32,
                        nu,
                        ki,
                        self.n_head as i32,
                        self.n_head_kv as i32,
                        self.dh as i32,
                        self.swa_window as i32,
                        1,
                        l.max_ctx as i32,
                    );
                    if l.wo.ty == WeightType::Q4_0 || (nax_bf16 && k_len <= 8) {
                        ops::rad_quantize_q8_1(s, self.attn_out.ptr as *const f32, self.xq.ptr, q_dim, tot_b);
                    }
                }
            }

            #[cfg(target_os = "macos")]
            let nax_aligned_proj = n_users == 1 || k_len == 4 || k_len == 8;
            #[cfg(target_os = "macos")]
            if nax_bf16 && nax_aligned_proj {
                ops::rad_dflash2_proj_conv_add_bf16(s, l.wo.buf.ptr as *const u16, self.xq.ptr, self.dyn_buf.ptr as *const f32, l.attn_conv_base.ptr as *const f32, self.x.ptr as *mut f32, e, q_dim, gs, 1 | (ki << 8), tot_b);
            } else if l.wo.ty == WeightType::Q4_0 && nax_aligned_proj && (tot_b == 4 || tot_b == 6 || tot_b == 8 || nax_bf16) {
                ops::rad_dflash2_proj_conv_add_q4(s, l.wo.buf.ptr as *const u8, self.xq.ptr, self.dyn_buf.ptr as *const f32, l.attn_conv_base.ptr as *const f32, self.x.ptr as *mut f32, e, q_dim, gs, 1 | (ki << 8), tot_b);
            } else {
                self.gemm_w(s, &l.wo, self.attn_out.ptr as *const f32, self.xq.ptr, self.o_out.ptr as *mut f32, e, q_dim, tot_b);
                ops::rad_dflash2_conv_add(s, self.o_out.ptr as *const f32, self.dyn_buf.ptr as *const f32, l.attn_conv_base.ptr as *const f32, self.x.ptr as *mut f32, e, ki, gs, 1, tot_b);
            }
            #[cfg(not(target_os = "macos"))]
            if l.wo.ty == WeightType::Q4_0 && n_users == 1 && (tot_b == 4 || tot_b == 6 || tot_b == 8) {
                ops::rad_dflash2_proj_conv_add_q4(s, l.wo.buf.ptr as *const u8, self.xq.ptr, self.dyn_buf.ptr as *const f32, l.attn_conv_base.ptr as *const f32, self.x.ptr as *mut f32, e, q_dim, gs, 1, tot_b);
            } else {
                self.gemm_w(s, &l.wo, self.attn_out.ptr as *const f32, self.xq.ptr, self.o_out.ptr as *mut f32, e, q_dim, tot_b);
                ops::rad_dflash2_conv_add(s, self.o_out.ptr as *const f32, self.dyn_buf.ptr as *const f32, l.attn_conv_base.ptr as *const f32, self.x.ptr as *mut f32, e, ki, gs, 1, tot_b);
            }

            if l.mlp_conv_proj.ty != WeightType::Bf16 {
                ops::rad_dflash2_rmsnorm_q8(s, self.x.ptr as *const f32, l.post_attn_norm.ptr as *const f32, self.x_norm.ptr as *mut f32, self.xq.ptr, e, tot_b, self.eps);
            } else {
                ops::rad_rmsnorm_batch(s, self.x.ptr as *const f32, l.post_attn_norm.ptr as *const f32, self.x_norm.ptr as *mut f32, e, tot_b, self.eps);
            }
            self.gemm_w(s, &l.mlp_conv_proj, self.x_norm.ptr as *const f32, self.xq.ptr, self.dyn_buf.ptr as *mut f32, dyn_dim, e, tot_b);
            if l.gate_proj.ty == WeightType::Q4_0 || nax_bf16 {
                ops::rad_dflash2_conv_q8(s, self.x_norm.ptr as *const f32, self.dyn_buf.ptr as *const f32, l.mlp_conv_base.ptr as *const f32, self.xq.ptr, e, ki, gs, 0, tot_b);
            } else {
                ops::rad_dflash2_conv(s, self.x_norm.ptr as *const f32, self.dyn_buf.ptr as *const f32, l.mlp_conv_base.ptr as *const f32, self.x_conv.ptr as *mut f32, e, ki, gs, 0, tot_b);
            }
            #[cfg(target_os = "macos")]
            if l.gate_proj.ty == WeightType::Q4_0 && l.down_proj.ty == WeightType::Q4_0 && (tot_b == 4 || tot_b == 6 || tot_b == 8 || (nax_bf16 && tot_b >= 2)) {
                ops::rad_dflash2_gu_swiglu_q8(s, l.gate_proj.buf.ptr as *const u8, l.up_proj.buf.ptr as *const u8, self.xq.ptr, self.gate.ptr, self.n_ff as i32, e, tot_b);
                if nax_aligned_proj {
                    ops::rad_dflash2_proj_conv_add_q4(s, l.down_proj.buf.ptr as *const u8, self.gate.ptr, self.dyn_buf.ptr as *const f32, l.mlp_conv_base.ptr as *const f32, self.x.ptr as *mut f32, e, self.n_ff as i32, gs, 1 | (ki << 8), tot_b);
                } else {
                    self.gemm_w(s, &l.down_proj, self.gate.ptr as *const f32, self.gate.ptr, self.ffn_out.ptr as *mut f32, e, self.n_ff as i32, tot_b);
                    ops::rad_dflash2_conv_add(s, self.ffn_out.ptr as *const f32, self.dyn_buf.ptr as *const f32, l.mlp_conv_base.ptr as *const f32, self.x.ptr as *mut f32, e, ki, gs, 1, tot_b);
                }
            } else if nax_bf16 && nax_aligned_proj {
                ops::rad_dflash2_gu_swiglu_bf16(s, l.gate_proj.buf.ptr as *const u16, l.up_proj.buf.ptr as *const u16, self.xq.ptr, self.gate.ptr, self.n_ff as i32, e, tot_b);
                ops::rad_dflash2_proj_conv_add_bf16(s, l.down_proj.buf.ptr as *const u16, self.gate.ptr, self.dyn_buf.ptr as *const f32, l.mlp_conv_base.ptr as *const f32, self.x.ptr as *mut f32, e, self.n_ff as i32, gs, 1 | (ki << 8), tot_b);
            } else {
                self.gemm_w(s, &l.gate_proj, self.x_conv.ptr as *const f32, self.xq.ptr, self.gate.ptr as *mut f32, self.n_ff as i32, e, tot_b);
                self.gemm_w(s, &l.up_proj, self.x_conv.ptr as *const f32, self.xq.ptr, self.up.ptr as *mut f32, self.n_ff as i32, e, tot_b);
                if l.down_proj.ty == WeightType::Q4_0 {
                    ops::rad_dspark_swiglu_q8(s, self.gate.ptr as *const f32, self.up.ptr as *const f32, self.xq.ptr, self.n_ff as i32, tot_b);
                } else {
                    ops::rad_dspark_swiglu(s, self.gate.ptr as *const f32, self.up.ptr as *const f32, self.gate.ptr as *mut f32, tot_b * self.n_ff as i32);
                }
                self.gemm_w(s, &l.down_proj, self.gate.ptr as *const f32, self.xq.ptr, self.ffn_out.ptr as *mut f32, e, self.n_ff as i32, tot_b);
                ops::rad_dflash2_conv_add(s, self.ffn_out.ptr as *const f32, self.dyn_buf.ptr as *const f32, l.mlp_conv_base.ptr as *const f32, self.x.ptr as *mut f32, e, ki, gs, 1, tot_b);
            }
            #[cfg(not(target_os = "macos"))]
            if l.gate_proj.ty == WeightType::Q4_0 && l.down_proj.ty == WeightType::Q4_0 && (tot_b == 4 || tot_b == 6 || tot_b == 8) {
                ops::rad_dflash2_gu_swiglu_q8(s, l.gate_proj.buf.ptr as *const u8, l.up_proj.buf.ptr as *const u8, self.xq.ptr, self.gate.ptr, self.n_ff as i32, e, tot_b);
                if n_users == 1 {
                    ops::rad_dflash2_proj_conv_add_q4(s, l.down_proj.buf.ptr as *const u8, self.gate.ptr, self.dyn_buf.ptr as *const f32, l.mlp_conv_base.ptr as *const f32, self.x.ptr as *mut f32, e, self.n_ff as i32, gs, 1, tot_b);
                } else {
                    self.gemm_w(s, &l.down_proj, self.gate.ptr as *const f32, self.gate.ptr, self.ffn_out.ptr as *mut f32, e, self.n_ff as i32, tot_b);
                    ops::rad_dflash2_conv_add(s, self.ffn_out.ptr as *const f32, self.dyn_buf.ptr as *const f32, l.mlp_conv_base.ptr as *const f32, self.x.ptr as *mut f32, e, ki, gs, 1, tot_b);
                }
            } else {
                self.gemm_w(s, &l.gate_proj, self.x_conv.ptr as *const f32, self.xq.ptr, self.gate.ptr as *mut f32, self.n_ff as i32, e, tot_b);
                self.gemm_w(s, &l.up_proj, self.x_conv.ptr as *const f32, self.xq.ptr, self.up.ptr as *mut f32, self.n_ff as i32, e, tot_b);
                if l.down_proj.ty == WeightType::Q4_0 {
                    ops::rad_dspark_swiglu_q8(s, self.gate.ptr as *const f32, self.up.ptr as *const f32, self.xq.ptr, self.n_ff as i32, tot_b);
                } else {
                    ops::rad_dspark_swiglu(s, self.gate.ptr as *const f32, self.up.ptr as *const f32, self.gate.ptr as *mut f32, tot_b * self.n_ff as i32);
                }
                self.gemm_w(s, &l.down_proj, self.gate.ptr as *const f32, self.xq.ptr, self.ffn_out.ptr as *mut f32, e, self.n_ff as i32, tot_b);
                ops::rad_dflash2_conv_add(s, self.ffn_out.ptr as *const f32, self.dyn_buf.ptr as *const f32, l.mlp_conv_base.ptr as *const f32, self.x.ptr as *mut f32, e, ki, gs, 1, tot_b);
            }
        }

    }

    unsafe fn enqueue_head_and_selector(&self, s: HipStream, target: &InklingEngine, n_users: usize, k_len: usize) {
        let e = self.n_embd as i32;
        let pred_per_u = k_len - 1;
        let n_pred = (n_users * pred_per_u) as i32;
        let h_pred_ptr: *const f32 = if n_users == 1 {
            let hp = (self.hidden.ptr as *mut f32).add(self.n_embd);
            ops::rad_dflash2_rmsnorm_q8(
                s,
                (self.x.ptr as *const f32).add(self.n_embd),
                self.output_norm.ptr as *const f32,
                hp,
                self.xq.ptr,
                e,
                n_pred,
                self.eps,
            );
            hp as *const f32
        } else {
            ops::rad_dflash2_rmsnorm_q8_pred_multi(
                s,
                self.x.ptr as *const f32,
                self.output_norm.ptr as *const f32,
                self.h_pred.ptr as *mut f32,
                self.xq.ptr,
                e,
                n_users as i32,
                k_len as i32,
                self.eps,
            );
            self.h_pred.ptr as *const f32
        };
        if target.output_is_q4() {
            if n_pred >= 12 {
                ops::rad_gemm_q4_0_wmma(s, target.output_ptr(), self.xq.ptr, self.logits.ptr as *mut f32, target.cfg.vocab_padded as i32, e, n_pred);
            } else {
                ops::rad_gemm_q4_0_sudot4(s, target.output_ptr(), self.xq.ptr, self.logits.ptr as *mut f32, target.cfg.vocab_padded as i32, e, n_pred);
            }
        } else {
            ops::rad_gemm_q8_0_sudot4(s, target.output_ptr(), self.xq.ptr, self.logits.ptr as *mut f32, target.cfg.vocab_padded as i32, e, n_pred);
        }

        ops::rad_dflash2_topk16(
            s,
            self.logits.ptr as *const f32,
            self.cand_ids.ptr as *mut i32,
            self.cand_vals.ptr as *mut f32,
            target.cfg.vocab_padded as i32,
            target.cfg.vocab_unpadded as i32,
            n_pred,
        );

        self.gemm_w(
            s,
            &self.sel_hidden_proj,
            h_pred_ptr,
            self.xq.ptr,
            self.h_proj.ptr as *mut f32,
            self.selector_rank as i32,
            e,
            n_pred,
        );

        ops::rad_dflash2_select_path(
            s,
            self.cand_ids.ptr as *const i32,
            self.cand_vals.ptr as *const f32,
            self.h_proj.ptr as *const f32,
            self.sel_pred_cb.ptr as *const u16,
            self.sel_succ_cb.ptr as *const u16,
            self.d_draft_toks.ptr as *mut i32,
            if n_users == 1 { self.d_best_b.ptr as *mut i32 } else { std::ptr::null_mut() },
            n_users as i32,
            k_len as i32,
            self.selector_rank as i32,
            self.final_softcap,
            if n_users == 1 { self.evict_alpha } else { 0.0f32 },
        );
    }

    unsafe fn enqueue_draft_seq(&self, s: HipStream, target: &InklingEngine, seq: usize, k_len: usize) {
        let e = self.n_embd as i32;
        ops::rad_embed_q8_0_norm(
            s,
            target.tok_embd_ptr(),
            target.tok_norm_ptr(),
            self.d_draft_toks.ptr as *const i32,
            self.anchors_emb.ptr as *mut f32,
            e,
        );
        ops::rad_dspark_init_multi(
            s,
            self.anchors_emb.ptr as *const f32,
            self.mask_embd.ptr as *const f32,
            self.x.ptr as *mut f32,
            e,
            1,
            k_len as i32,
        );
        self.enqueue_backbone(s, 1, k_len, Some(seq));
        self.enqueue_head_and_selector(s, target, 1, k_len);
    }

    unsafe fn enqueue_draft_multi(&self, s: HipStream, target: &InklingEngine, n_users: usize, k_len: usize) {
        let e = self.n_embd as i32;
        let nu = n_users as i32;
        let ki = k_len as i32;
        ops::rad_dspark_scatter_toks(s, self.d_anchors.ptr as *const i32, self.d_draft_toks.ptr as *mut i32, nu, ki, 0);
        ops::rad_embed_q8_0_norm_batch(
            s,
            target.tok_embd_ptr(),
            target.tok_norm_ptr(),
            self.d_anchors.ptr as *const i32,
            self.anchors_emb.ptr as *mut f32,
            e,
            nu,
        );
        ops::rad_dspark_init_multi(
            s,
            self.anchors_emb.ptr as *const f32,
            self.mask_embd.ptr as *const f32,
            self.x.ptr as *mut f32,
            e,
            nu,
            ki,
        );
        self.enqueue_backbone(s, n_users, k_len, None);
        self.enqueue_head_and_selector(s, target, n_users, k_len);
    }

    fn init_mask_embd(&self, target: &InklingEngine) {
        unsafe {
            ops::rad_embed_q8_0_norm(
                self.stream,
                target.tok_embd_ptr(),
                target.tok_norm_ptr(),
                self.d_mask_tok.ptr as *const i32,
                self.mask_embd.ptr as *mut f32,
                self.n_embd as i32,
            );
            rad_hip::hipStreamSynchronize(self.stream);
        }
    }

    pub fn capture_draft_graph(&mut self, target: &InklingEngine, k_len: usize) -> Result<()> {
        self.init_mask_embd(target);
        let k_len = k_len.min(self.block_size);
        let g = unsafe { CapturedGraph::capture(|s| self.enqueue_draft_seq(s, target, 0, k_len)) }.map_err(he)?;
        self.draft_graph = Some((k_len, g));
        Ok(())
    }

    pub fn draft_enqueue_on(
        &mut self,
        seq: usize,
        anchor_tok: i32,
        target: &InklingEngine,
        k_len: usize,
        stream: HipStream,
    ) -> Result<*const core::ffi::c_void> {
        let k_len = k_len.min(self.block_size);
        let pos0 = if seq == 0 { self.ctx_len } else { self.seq_ctx_len[seq] };
        if seq == 0 {
            let use_graph = self.draft_graph.as_ref().map(|(gk, _)| *gk == k_len).unwrap_or(false);
            if use_graph {
                let (_, ref g) = self.draft_graph.as_ref().unwrap();
                self.d_draft_toks.copy_from(&anchor_tok.to_le_bytes(), Some(stream)).map_err(he)?;
                self.d_pos.copy_from(&pos0.to_le_bytes(), Some(stream)).map_err(he)?;
                g.launch_on(stream).map_err(he)?;
            } else {
                self.d_draft_toks.copy_from(&anchor_tok.to_le_bytes(), Some(stream)).map_err(he)?;
                self.d_pos.copy_from(&pos0.to_le_bytes(), Some(stream)).map_err(he)?;
                unsafe {
                    self.enqueue_draft_seq(stream, target, 0, k_len);
                }
            }
        } else {
            let key = (seq, k_len);
            if !self.seq_draft_graphs.contains_key(&key) {
                let g = unsafe { CapturedGraph::capture(|s| self.enqueue_draft_seq(s, target, seq, k_len)) }.map_err(he)?;
                self.seq_draft_graphs.insert(key, g);
            }
            let g = self.seq_draft_graphs.get(&key).unwrap();
            self.d_draft_toks.copy_from(&anchor_tok.to_le_bytes(), Some(stream)).map_err(he)?;
            self.d_pos.copy_from(&pos0.to_le_bytes(), Some(stream)).map_err(he)?;
            g.launch_on(stream).map_err(he)?;
        }
        Ok(self.d_draft_toks.ptr as *const core::ffi::c_void)
    }

    pub fn draft_enqueue_evict_on(
        &mut self,
        seq: usize,
        anchor_tok: i32,
        target: &InklingEngine,
        k_len: usize,
        stream: HipStream,
    ) -> Result<(*const core::ffi::c_void, usize)> {
        let k = k_len.min(self.block_size);
        let d_ptr = self.draft_enqueue_on(seq, anchor_tok, target, k, stream)?;
        if self.evict_alpha > 0.0f32 && k == 8 {
            let pin = self.h_best_b_pinned.ptr as *mut i32;
            let rc = unsafe {
                let r = rad_hip::hipMemcpyAsync(
                    pin as *mut core::ffi::c_void,
                    self.d_best_b.ptr,
                    4,
                    rad_hip::HIP_MEMCPY_DEVICE_TO_HOST,
                    stream,
                );
                let s = rad_hip::hipStreamSynchronize(stream);
                if r != rad_hip::HIP_SUCCESS { r } else { s }
            };
            if rc != rad_hip::HIP_SUCCESS {
                return Err(he(rc));
            }
            let b = unsafe { *pin } as usize;
            let verify_b = if b == 2 || b == 3 || b == 4 || b == 6 || b == 8 { b } else { k };
            return Ok((d_ptr, verify_b));
        }
        Ok((d_ptr, k))
    }

    pub fn draft(&mut self, anchor_tok: i32, target: &InklingEngine, k_len: usize) -> Result<Vec<i32>> {
        let k_len = k_len.min(self.block_size);
        let pos0 = self.ctx_len;
        let use_graph = self.draft_graph.as_ref().map(|(gk, _)| *gk == k_len).unwrap_or(false);
        if use_graph {
            let (_, ref g) = self.draft_graph.as_ref().unwrap();
            self.d_draft_toks.copy_from(&anchor_tok.to_le_bytes(), Some(self.stream)).map_err(he)?;
            self.d_pos.copy_from(&pos0.to_le_bytes(), Some(self.stream)).map_err(he)?;
            g.launch_on(self.stream).map_err(he)?;
        } else {
            self.d_draft_toks.copy_from(&anchor_tok.to_le_bytes(), Some(self.stream)).map_err(he)?;
            self.d_pos.copy_from(&pos0.to_le_bytes(), Some(self.stream)).map_err(he)?;
            unsafe {
                self.enqueue_draft_seq(self.stream, target, 0, k_len);
            }
        }
        let mut out_b = vec![0u8; k_len * 4];
        let rc = unsafe {
            let r = rad_hip::hipMemcpyAsync(out_b.as_mut_ptr() as *mut core::ffi::c_void, self.d_draft_toks.ptr, k_len * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST, self.stream);
            rad_hip::hipStreamSynchronize(self.stream);
            r
        };
        if rc != rad_hip::HIP_SUCCESS {
            return Err(he(rc));
        }
        Ok(out_b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    pub fn draft_seq(&mut self, seq: usize, anchor_tok: i32, target: &InklingEngine, k_len: usize) -> Result<Vec<i32>> {
        let k_len = k_len.min(self.block_size);
        let ctx_len = self.seq_ctx_len[seq];
        let pos0 = ctx_len;
        let key = (seq, k_len);
        if !self.seq_draft_graphs.contains_key(&key) {
            let g = unsafe { CapturedGraph::capture(|s| self.enqueue_draft_seq(s, target, seq, k_len)) }.map_err(he)?;
            self.seq_draft_graphs.insert(key, g);
        }
        let g = self.seq_draft_graphs.get(&key).unwrap();
        self.d_draft_toks.copy_from(&anchor_tok.to_le_bytes(), Some(self.stream)).map_err(he)?;
        self.d_pos.copy_from(&pos0.to_le_bytes(), Some(self.stream)).map_err(he)?;
        g.launch_on(self.stream).map_err(he)?;
        let mut out_b = vec![0u8; k_len * 4];
        let rc = unsafe {
            let r = rad_hip::hipMemcpyAsync(out_b.as_mut_ptr() as *mut core::ffi::c_void, self.d_draft_toks.ptr, k_len * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST, self.stream);
            rad_hip::hipStreamSynchronize(self.stream);
            r
        };
        if rc != rad_hip::HIP_SUCCESS {
            return Err(he(rc));
        }
        Ok(out_b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    pub fn draft_multi_enqueue_on(
        &mut self,
        seq_ids: &[i32],
        anchor_toks: &[i32],
        target: &InklingEngine,
        k_len: usize,
        stream: HipStream,
    ) -> Result<(*const core::ffi::c_void, usize)> {
        let n_users = seq_ids.len();
        assert_eq!(n_users, anchor_toks.len());
        let k_len = k_len.min(self.block_size);
        let ctx_lens: Vec<i32> = seq_ids.iter().map(|&s| self.seq_ctx_len[s as usize]).collect();
        let seq_bytes = unsafe { std::slice::from_raw_parts(seq_ids.as_ptr() as *const u8, n_users * 4) };
        let anc_bytes = unsafe { std::slice::from_raw_parts(anchor_toks.as_ptr() as *const u8, n_users * 4) };
        let ctx_bytes = unsafe { std::slice::from_raw_parts(ctx_lens.as_ptr() as *const u8, n_users * 4) };
        let key = (n_users, k_len);
        if !self.mask_embd_ready {
            self.init_mask_embd(target);
            self.mask_embd_ready = true;
        }
        let hits = self.multi_draft_hits.entry(key).or_insert(0);
        *hits = hits.saturating_add(1);
        let pow2_u = n_users == 2 || n_users == 4 || n_users == 8 || n_users == 16;
        let cap_thresh = if k_len <= 8 && (cfg!(target_os = "macos") || pow2_u) {
            1
        } else if k_len <= 8 {
            2
        } else {
            4
        };
        let use_graph = self.multi_draft_graphs.contains_key(&key) || *hits >= cap_thresh;
        if use_graph && !self.multi_draft_graphs.contains_key(&key) {
            let g = unsafe { CapturedGraph::capture(|s| self.enqueue_draft_multi(s, target, n_users, k_len)) }.map_err(he)?;
            self.multi_draft_graphs.insert(key, g);
        }
        self.d_seq_ids.copy_from(seq_bytes, Some(stream)).map_err(he)?;
        self.d_anchors.copy_from(anc_bytes, Some(stream)).map_err(he)?;
        self.d_pos.copy_from(ctx_bytes, Some(stream)).map_err(he)?;
        self.d_ctx_len.copy_from(ctx_bytes, Some(stream)).map_err(he)?;
        if use_graph {
            self.multi_draft_graphs.get(&key).unwrap().launch_on(stream).map_err(he)?;
        } else {
            unsafe { self.enqueue_draft_multi(stream, target, n_users, k_len); }
        }
        Ok((self.d_draft_toks.ptr as *const core::ffi::c_void, k_len))
    }

    pub fn draft_multi(&mut self, seq_ids: &[i32], anchor_toks: &[i32], target: &InklingEngine, k_len: usize) -> Result<Vec<Vec<i32>>> {
        let n_users = seq_ids.len();
        let stream = self.stream;
        let (d_ptr, k_len) = self.draft_multi_enqueue_on(seq_ids, anchor_toks, target, k_len, stream)?;
        let mut out_b = vec![0u8; n_users * k_len * 4];
        let rc = unsafe {
            let r = rad_hip::hipMemcpyAsync(out_b.as_mut_ptr() as *mut core::ffi::c_void, d_ptr, n_users * k_len * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST, stream);
            rad_hip::hipStreamSynchronize(stream);
            r
        };
        if rc != rad_hip::HIP_SUCCESS {
            return Err(he(rc));
        }
        let flat: Vec<i32> = out_b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
        Ok(flat.chunks_exact(k_len).map(|c| c.to_vec()).collect())
    }

    pub fn save_prompt_checkpoint(&mut self, seq: usize) -> Result<()> {
        if seq >= self.prompt_ckpts.len() || seq >= 4 {
            return Ok(());
        }
        let ctx_len = if seq == 0 { self.ctx_len } else { self.seq_ctx_len[seq] };
        if self.prompt_ckpts[seq].is_none() {
            let dev_id = rad_hip::get_device().unwrap_or(0);
            let free_vram = rad_hip::mem_info(dev_id).map(|(f, _)| f).unwrap_or(usize::MAX);
            if free_vram < 2_000_000_000 {
                return Ok(());
            }
            let mut k_caches = Vec::with_capacity(self.layers.len());
            let mut v_caches = Vec::with_capacity(self.layers.len());
            for l in &self.layers {
                let b = self.n_head_kv * l.max_ctx * self.dh * 2;
                k_caches.push(DevBuf::new(b).map_err(he)?);
                v_caches.push(DevBuf::new(b).map_err(he)?);
            }
            self.prompt_ckpts[seq] = Some(DFlash2Checkpoint { ctx_len, k_caches, v_caches });
        }
        let ckpt = self.prompt_ckpts[seq].as_mut().unwrap();
        for (i, l) in self.layers.iter().enumerate() {
            let b = self.n_head_kv * l.max_ctx * self.dh * 2;
            unsafe {
                rad_hip::hipMemcpyAsync(ckpt.k_caches[i].ptr, (l.k_cache.ptr as *const u8).add(seq * b) as *const core::ffi::c_void, b, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, self.stream);
                rad_hip::hipMemcpyAsync(ckpt.v_caches[i].ptr, (l.v_cache.ptr as *const u8).add(seq * b) as *const core::ffi::c_void, b, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, self.stream);
            }
        }
        unsafe { rad_hip::hipStreamSynchronize(self.stream) };
        ckpt.ctx_len = ctx_len;
        Ok(())
    }

    pub fn restore_prompt_checkpoint(&mut self, seq: usize, expected_ctx: i32) -> Result<bool> {
        if seq >= self.prompt_ckpts.len() {
            return Ok(false);
        }
        let Some(ref ckpt) = self.prompt_ckpts[seq] else {
            return Ok(false);
        };
        if ckpt.ctx_len != expected_ctx {
            return Ok(false);
        }
        for (i, l) in self.layers.iter().enumerate() {
            let b = self.n_head_kv * l.max_ctx * self.dh * 2;
            unsafe {
                rad_hip::hipMemcpyAsync((l.k_cache.ptr as *mut u8).add(seq * b) as *mut core::ffi::c_void, ckpt.k_caches[i].ptr, b, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, self.stream);
                rad_hip::hipMemcpyAsync((l.v_cache.ptr as *mut u8).add(seq * b) as *mut core::ffi::c_void, ckpt.v_caches[i].ptr, b, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, self.stream);
            }
        }
        unsafe { rad_hip::hipStreamSynchronize(self.stream) };
        self.seq_ctx_len[seq] = expected_ctx;
        if seq == 0 {
            self.ctx_len = expected_ctx;
        }
        Ok(true)
    }

    pub fn tree_b(&self) -> usize {
        if self.tree_b >= 2 && self.tree_b <= 32 {
            self.tree_b
        } else {
            0
        }
    }

    unsafe fn enqueue_draft_tree_seq(&self, s: HipStream, target: &InklingEngine, seq: usize, k_len: usize, tree_b: usize) {
        let e = self.n_embd as i32;
        let n_pred = (k_len - 1) as i32;
        ops::rad_embed_q8_0_norm(
            s,
            target.tok_embd_ptr(),
            target.tok_norm_ptr(),
            self.d_tree_toks.ptr as *const i32,
            self.anchors_emb.ptr as *mut f32,
            e,
        );
        ops::rad_dspark_init_multi(
            s,
            self.anchors_emb.ptr as *const f32,
            self.mask_embd.ptr as *const f32,
            self.x.ptr as *mut f32,
            e,
            1,
            k_len as i32,
        );
        self.enqueue_backbone(s, 1, k_len, Some(seq));
        let hp = (self.hidden.ptr as *mut f32).add(self.n_embd);
        ops::rad_dflash2_rmsnorm_q8(
            s,
            (self.x.ptr as *const f32).add(self.n_embd),
            self.output_norm.ptr as *const f32,
            hp,
            self.xq.ptr,
            e,
            n_pred,
            self.eps,
        );
        if target.output_is_q4() {
            ops::rad_gemm_q4_0_sudot4(s, target.output_ptr(), self.xq.ptr, self.logits.ptr as *mut f32, target.cfg.vocab_padded as i32, e, n_pred);
        } else {
            ops::rad_gemm_q8_0_sudot4(s, target.output_ptr(), self.xq.ptr, self.logits.ptr as *mut f32, target.cfg.vocab_padded as i32, e, n_pred);
        }
        ops::rad_dflash2_topk16(
            s,
            self.logits.ptr as *const f32,
            self.cand_ids.ptr as *mut i32,
            self.cand_vals.ptr as *mut f32,
            target.cfg.vocab_padded as i32,
            target.cfg.vocab_unpadded as i32,
            n_pred,
        );
        self.gemm_w(s, &self.sel_hidden_proj, hp as *const f32, self.xq.ptr, self.h_proj.ptr as *mut f32, self.selector_rank as i32, e, n_pred);
        ops::rad_dflash2_select_tree(
            s,
            self.cand_ids.ptr as *const i32,
            self.cand_vals.ptr as *const f32,
            self.h_proj.ptr as *const f32,
            self.sel_pred_cb.ptr as *const u16,
            self.sel_succ_cb.ptr as *const u16,
            self.d_tree_toks.ptr as *mut i32,
            self.d_tree_parent.ptr as *mut i32,
            self.d_tree_depth.ptr as *mut i32,
            self.d_tree_anc.ptr as *mut u32,
            self.d_best_b.ptr as *mut i32,
            k_len as i32,
            tree_b as i32,
            self.selector_rank as i32,
            self.final_softcap,
            self.tree_alpha,
        );
    }

    pub fn draft_tree_enqueue_on(
        &mut self,
        seq: usize,
        anchor_tok: i32,
        target: &InklingEngine,
        k_len: usize,
        stream: HipStream,
    ) -> Result<(*const core::ffi::c_void, *const i32, *const i32, *const u32, usize)> {
        let k_len = k_len.min(self.block_size);
        let tb = self.tree_b.clamp(2, 32);
        let pos0 = if seq == 0 { self.ctx_len } else { self.seq_ctx_len[seq] };
        let key = (seq, k_len);
        if !self.tree_draft_graphs.contains_key(&key) {
            if !self.mask_embd_ready {
                self.init_mask_embd(target);
                self.mask_embd_ready = true;
            }
            let g = unsafe { CapturedGraph::capture(|s| self.enqueue_draft_tree_seq(s, target, seq, k_len, tb)) }.map_err(he)?;
            self.tree_draft_graphs.insert(key, g);
        }
        let g = self.tree_draft_graphs.get(&key).unwrap();
        #[cfg(target_os = "macos")]
        let used_idle = if unsafe { ops::rad_mtl_stream_idle(stream) != 0 } {
            unsafe {
                *(self.d_tree_toks.ptr as *mut i32) = anchor_tok;
                *(self.d_pos.ptr as *mut i32) = pos0;
            }
            true
        } else {
            false
        };
        #[cfg(not(target_os = "macos"))]
        let used_idle = false;
        if !used_idle {
            self.d_tree_toks.copy_from(&anchor_tok.to_le_bytes(), Some(stream)).map_err(he)?;
            self.d_pos.copy_from(&pos0.to_le_bytes(), Some(stream)).map_err(he)?;
        }
        g.launch_on(stream).map_err(he)?;
        let verify_b = if self.tree_alpha > 0.0f32 {
            let b = {
                #[cfg(target_os = "macos")]
                {
                    let rc = unsafe { rad_hip::hipStreamSynchronize(stream) };
                    if rc != rad_hip::HIP_SUCCESS { return Err(he(rc)); }
                    (unsafe { *(self.d_best_b.ptr as *const i32) }) as usize
                }
                #[cfg(not(target_os = "macos"))]
                {
                    let pin = self.h_best_b_pinned.ptr as *mut i32;
                    let rc = unsafe {
                        let r = rad_hip::hipMemcpyAsync(pin as *mut core::ffi::c_void, self.d_best_b.ptr, 4, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST, stream);
                        let s = rad_hip::hipStreamSynchronize(stream);
                        if r != rad_hip::HIP_SUCCESS { r } else { s }
                    };
                    if rc != rad_hip::HIP_SUCCESS { return Err(he(rc)); }
                    (unsafe { *pin }) as usize
                }
            };
            if b >= 2 && b <= tb { b } else { tb }
        } else {
            tb
        };
        Ok((
            self.d_tree_toks.ptr as *const core::ffi::c_void,
            self.d_tree_parent.ptr as *const i32,
            self.d_tree_depth.ptr as *const i32,
            self.d_tree_anc.ptr as *const u32,
            verify_b,
        ))
    }

    pub fn inject_target_feats_tree_seq_async(&mut self, seq: usize, bsc_feats: *const f32, max_batch: usize, path: &[i32], pos0: i32) -> Result<()> {
        let n_tok = path.len();
        if n_tok == 0 {
            return Ok(());
        }
        let e = self.n_embd as i32;
        let kv_dim = (self.n_head_kv * self.dh) as i32;
        let ci = n_tok as i32;
        #[cfg(target_os = "macos")]
        let used_idle = if unsafe { ops::rad_mtl_stream_idle(self.stream) != 0 } {
            unsafe {
                std::ptr::copy_nonoverlapping(path.as_ptr(), self.d_tree_path.ptr as *mut i32, n_tok);
                *(self.d_inj_pos0.ptr as *mut i32) = pos0;
            }
            true
        } else {
            false
        };
        #[cfg(not(target_os = "macos"))]
        let used_idle = false;
        if !used_idle {
            let path_bytes = unsafe { std::slice::from_raw_parts(path.as_ptr() as *const u8, n_tok * 4) };
            self.d_tree_path.copy_from(path_bytes, Some(self.stream)).map_err(he)?;
            self.d_inj_pos0.copy_from(&pos0.to_le_bytes(), Some(self.stream)).map_err(he)?;
        }
        let key = (seq, bsc_feats as usize, n_tok);
        if !self.tree_inject_graphs.contains_key(&key) {
            let g = unsafe {
                CapturedGraph::capture(|s| {
                    ops::rad_gather_dspark_feats_tree(s, bsc_feats, self.inj_feats.ptr as *mut f32, self.d_tree_path.ptr as *const i32, max_batch as i32, e, ci);
                    if self.fc.ty == WeightType::Q4_0 {
                        ops::rad_quantize_q8_1(s, self.inj_feats.ptr as *const f32, self.inj_xq.ptr, 4 * e, ci);
                    }
                    self.gemm_w(s, &self.fc, self.inj_feats.ptr as *const f32, self.inj_xq.ptr, self.inj_proj.ptr as *mut f32, e, 4 * e, ci);
                    if self.layers[0].wk.ty == WeightType::Q4_0 {
                        ops::rad_dflash2_rmsnorm_q8(s, self.inj_proj.ptr as *const f32, self.hidden_norm.ptr as *const f32, self.inj_normed.ptr as *mut f32, self.inj_xq.ptr, e, ci, self.eps);
                    } else {
                        ops::rad_rmsnorm_batch(s, self.inj_proj.ptr as *const f32, self.hidden_norm.ptr as *const f32, self.inj_normed.ptr as *mut f32, e, ci, self.eps);
                    }
                    for l in &self.layers {
                        let kv_off = seq * self.n_head_kv * l.max_ctx * self.dh;
                        if l.wk.ty == WeightType::Q4_0 && l.wv.ty == WeightType::Q4_0 && n_tok <= 8 {
                            ops::rad_dflash2_kv_q4(s, l.wk.buf.ptr as *const u8, l.wv.buf.ptr as *const u8, self.inj_xq.ptr, self.inj_k.ptr as *mut f32, self.inj_v.ptr as *mut f32, kv_dim, e, ci);
                        } else {
                            self.gemm_w(s, &l.wk, self.inj_normed.ptr as *const f32, self.inj_xq.ptr, self.inj_k.ptr as *mut f32, kv_dim, e, ci);
                            self.gemm_w(s, &l.wv, self.inj_normed.ptr as *const f32, self.inj_xq.ptr, self.inj_v.ptr as *mut f32, kv_dim, e, ci);
                        }
                        ops::rad_dflash2_rope_norm_ctx_batch_dpos(
                            s,
                            self.inj_k.ptr as *const f32,
                            self.inj_v.ptr as *const f32,
                            l.k_norm.ptr as *const f32,
                            (l.k_cache.ptr as *mut u16).add(kv_off),
                            (l.v_cache.ptr as *mut u16).add(kv_off),
                            self.d_inj_pos0.ptr as *const i32,
                            l.max_ctx as i32,
                            self.n_head_kv as i32,
                            self.dh as i32,
                            self.freq_base,
                            1,
                            ci,
                        );
                    }
                })
            }.map_err(he)?;
            self.tree_inject_graphs.insert(key, g);
        }
        let g = self.tree_inject_graphs.get(&key).unwrap();
        g.launch_on(self.stream).map_err(he)?;
        self.seq_ctx_len[seq] = pos0 + ci;
        if seq == 0 {
            self.ctx_len = pos0 + ci;
        }
        Ok(())
    }
}
