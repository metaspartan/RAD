use anyhow::Result;
use rad_hip::{DevBuf, HipStream};
use std::collections::HashMap;
use std::path::Path;
use crate::arch::ops_ext;
use crate::arch::standard::StandardLlm;
use crate::ops;
use crate::qwen_mtp::SuffixIndex;
use crate::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, GpuLinear, LinearFormat, WeightSource};

pub struct UBTreeProposal {
    pub tokens: Vec<i32>,
    pub parents: Vec<i32>,
    pub depths: Vec<i32>,
    pub anc: Vec<u64>,
}

struct UBTreeLayer {
    input_norm: DevBuf,
    post_attn_norm: DevBuf,
    q_norm: Option<DevBuf>,
    k_norm: Option<DevBuf>,
    wq: GpuLinear,
    wk: GpuLinear,
    wv: GpuLinear,
    wo: GpuLinear,
    w_gate: GpuLinear,
    w_up: GpuLinear,
    w_down: GpuLinear,
    k_cache: DevBuf,
    v_cache: DevBuf,
}

pub struct UBTreeDrafter {
    pub n_layers: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub dh: usize,
    pub n_ff: usize,
    pub vocab_size: usize,
    pub block_size: usize,
    pub mask_token_id: i32,
    pub target_layer_ids: Vec<usize>,
    pub rank: usize,
    pub candidate_k: usize,
    pub supertree_width: usize,
    pub default_tree_nodes: usize,
    pub depth_bonus: f32,
    pub rope_theta: f32,
    pub eps: f32,
    pub max_ctx: usize,
    pub ctx_len: usize,
    fc: GpuLinear,
    hidden_norm: DevBuf,
    output_norm: DevBuf,
    sel_hidden_proj: GpuLinear,
    pred_in: GpuLinear,
    pred_out: GpuLinear,
    succ_in: GpuLinear,
    succ_out: GpuLinear,
    alpha_scales: Vec<f32>,
    lam_scales: Vec<f32>,
    layers: Vec<UBTreeLayer>,
    d_toks: DevBuf,
    d_pos: DevBuf,
    d_kv_pos: DevBuf,
    inj_feats: DevBuf,
    inj_proj: DevBuf,
    inj_norm: DevBuf,
    inj_k: DevBuf,
    inj_v: DevBuf,
    inj_q_dummy: DevBuf,
    x: DevBuf,
    x_norm: DevBuf,
    q_buf: DevBuf,
    k_buf: DevBuf,
    v_buf: DevBuf,
    attn_out: DevBuf,
    proj_out: DevBuf,
    gate_buf: DevBuf,
    up_buf: DevBuf,
    act_buf: DevBuf,
    xq_buf: DevBuf,
    h_out: DevBuf,
    h_gate: DevBuf,
    uniq_toks_dev: DevBuf,
    uniq_emb: DevBuf,
    fac_mid: DevBuf,
    fac_mid2: DevBuf,
    pred_f_dev: DevBuf,
    succ_f_dev: DevBuf,
    suffix: SuffixIndex,
    stream: HipStream,
}

unsafe impl Send for UBTreeDrafter {}

impl UBTreeDrafter {
    pub fn load(path: &Path, max_ctx: usize, prefer_q4: bool) -> Result<Self> {
        let cfg_path = if path.is_dir() {
            path.join("config.json")
        } else {
            path.parent().unwrap_or_else(|| Path::new(".")).join("config.json")
        };
        let cfg_val: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&cfg_path)?)?;
        let df = &cfg_val["dflash_config"];
        let ubt = if cfg_val.get("ubtree_config").is_some() {
            &cfg_val["ubtree_config"]
        } else {
            &df["bigram_selector"]
        };

        let n_layers = cfg_val["num_hidden_layers"].as_u64().unwrap_or(5) as usize;
        let n_embd = cfg_val["hidden_size"].as_u64().unwrap_or(5120) as usize;
        let n_head = cfg_val["num_attention_heads"].as_u64().unwrap_or(24) as usize;
        let n_head_kv = cfg_val["num_key_value_heads"].as_u64().unwrap_or(4) as usize;
        let dh = cfg_val["head_dim"].as_u64().unwrap_or((n_embd / n_head) as u64) as usize;
        let n_ff = cfg_val["intermediate_size"].as_u64().unwrap_or(17408) as usize;
        let vocab_size = cfg_val["vocab_size"].as_u64().unwrap_or(248320) as usize;
        let block_size = df["block_size"]
            .as_u64()
            .or_else(|| cfg_val["block_size"].as_u64())
            .unwrap_or(16) as usize;
        let mask_token_id = df["mask_token_id"]
            .as_i64()
            .or_else(|| cfg_val["mask_token_id"].as_i64())
            .unwrap_or(248319) as i32;
        let target_layer_ids: Vec<usize> = df["target_layer_ids"]
            .as_array()
            .or_else(|| cfg_val["target_layer_ids"].as_array())
            .map(|a| a.iter().filter_map(|v| v.as_u64().map(|x| x as usize)).collect())
            .unwrap_or_else(|| vec![5, 19, 33, 47, 61]);
        let rank = ubt["rank"].as_u64().unwrap_or(256) as usize;
        let candidate_k = (ubt["candidate_k"].as_u64().unwrap_or(64) as usize).min(64);
        let supertree_width = ubt["tree_supertree_width"].as_u64().unwrap_or(12) as usize;
        let default_tree_nodes = (ubt["tree_budget"].as_u64().unwrap_or(31) as usize + 1).min(32);
        let depth_bonus = ubt["tree_depth_bonus"].as_f64().unwrap_or(0.0) as f32;
        let fac_hidden = ubt["factorizer_hidden_width"].as_u64().unwrap_or(512) as usize;
        let rope_theta = cfg_val["rope_theta"]
            .as_f64()
            .or_else(|| cfg_val["rope_parameters"]["rope_theta"].as_f64())
            .unwrap_or(10_000_000.0) as f32;
        let eps = cfg_val["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32;

        let src = WeightSource::open(path)?;
        let lin_fmt = if prefer_q4 { LinearFormat::Q4_0 } else { LinearFormat::Q8_0 };
        let fc = src.load_linear_gpu("fc.weight", None, lin_fmt)?;
        let hidden_norm = src.load_f32_dev("hidden_norm.weight")?;
        let output_norm = src.load_f32_dev("norm.weight")?;

        let sel_pref = if src.has_tensor("ubtree_selector.hidden_projection.weight") {
            "ubtree_selector"
        } else {
            "bigram_selector"
        };
        let sel_hidden_proj = src.load_linear_gpu(&format!("{sel_pref}.hidden_projection.weight"), None, LinearFormat::F32)?;
        let pred_in = src.load_linear_gpu(&format!("{sel_pref}.tied_token_factorizer.predecessor_mlp.input_projection.weight"), None, LinearFormat::F32)?;
        let pred_out = src.load_linear_gpu(&format!("{sel_pref}.tied_token_factorizer.predecessor_mlp.output_projection.weight"), None, LinearFormat::F32)?;
        let succ_in = src.load_linear_gpu(&format!("{sel_pref}.tied_token_factorizer.successor_mlp.input_projection.weight"), None, LinearFormat::F32)?;
        let succ_out = src.load_linear_gpu(&format!("{sel_pref}.tied_token_factorizer.successor_mlp.output_projection.weight"), None, LinearFormat::F32)?;
        let unary_ls = src.load_f32(&format!("{sel_pref}.depth_conditioner.unary_log_scale"))?;
        let corr_ls = src.load_f32(&format!("{sel_pref}.depth_conditioner.correction_log_scale"))?;
        let alpha_scales: Vec<f32> = unary_ls.into_iter().map(|v| v.exp()).collect();
        let lam_scales: Vec<f32> = corr_ls.into_iter().map(|v| v.exp()).collect();

        let kv_cap = max_ctx + block_size + 64;
        let kv_bytes = kv_cap * n_head_kv * dh * 2;
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let p = format!("layers.{i}");
            let mut k_cache = dev_alloc(kv_bytes)?;
            let mut v_cache = dev_alloc(kv_bytes)?;
            let _ = k_cache.zero();
            let _ = v_cache.zero();
            let q_norm = src.load_f32_dev(&format!("{p}.self_attn.q_norm.weight")).ok();
            let k_norm = src.load_f32_dev(&format!("{p}.self_attn.k_norm.weight")).ok();
            layers.push(UBTreeLayer {
                input_norm: src.load_f32_dev(&format!("{p}.input_layernorm.weight"))?,
                post_attn_norm: src.load_f32_dev(&format!("{p}.post_attention_layernorm.weight"))?,
                q_norm,
                k_norm,
                wq: src.load_linear_gpu(&format!("{p}.self_attn.q_proj.weight"), None, lin_fmt)?,
                wk: src.load_linear_gpu(&format!("{p}.self_attn.k_proj.weight"), None, lin_fmt)?,
                wv: src.load_linear_gpu(&format!("{p}.self_attn.v_proj.weight"), None, lin_fmt)?,
                wo: src.load_linear_gpu(&format!("{p}.self_attn.o_proj.weight"), None, lin_fmt)?,
                w_gate: src.load_linear_gpu(&format!("{p}.mlp.gate_proj.weight"), None, lin_fmt)?,
                w_up: src.load_linear_gpu(&format!("{p}.mlp.up_proj.weight"), None, lin_fmt)?,
                w_down: src.load_linear_gpu(&format!("{p}.mlp.down_proj.weight"), None, lin_fmt)?,
                k_cache,
                v_cache,
            });
        }

        let inj_chunk = 256usize;
        let n_cap = target_layer_ids.len().max(1);
        let q_dim = n_head * dh;
        let kv_dim = n_head_kv * dh;
        let max_k = (n_cap * n_embd).max(n_ff).max(q_dim);
        let max_uniq = (block_size * candidate_k + 4).max(1024);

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
            vocab_size,
            block_size,
            mask_token_id,
            target_layer_ids,
            rank,
            candidate_k,
            supertree_width,
            default_tree_nodes,
            depth_bonus,
            rope_theta,
            eps,
            max_ctx: kv_cap,
            ctx_len: 0,
            fc,
            hidden_norm,
            output_norm,
            sel_hidden_proj,
            pred_in,
            pred_out,
            succ_in,
            succ_out,
            alpha_scales,
            lam_scales,
            layers,
            d_toks: dev_alloc(inj_chunk * 4)?,
            d_pos: dev_alloc(inj_chunk * 4)?,
            d_kv_pos: dev_alloc(inj_chunk * 4)?,
            inj_feats: dev_alloc(inj_chunk * n_cap * n_embd * 4)?,
            inj_proj: dev_alloc(inj_chunk * n_embd * 4)?,
            inj_norm: dev_alloc(inj_chunk * n_embd * 4)?,
            inj_k: dev_alloc(inj_chunk * kv_dim * 4)?,
            inj_v: dev_alloc(inj_chunk * kv_dim * 4)?,
            inj_q_dummy: dev_alloc(inj_chunk * q_dim * 4)?,
            x: dev_alloc(block_size * n_embd * 4)?,
            x_norm: dev_alloc(block_size * n_embd * 4)?,
            q_buf: dev_alloc(block_size * q_dim * 4)?,
            k_buf: dev_alloc(block_size * kv_dim * 4)?,
            v_buf: dev_alloc(block_size * kv_dim * 4)?,
            attn_out: dev_alloc(block_size * q_dim * 4)?,
            proj_out: dev_alloc(block_size * n_embd * 4)?,
            gate_buf: dev_alloc(block_size * n_ff * 4)?,
            up_buf: dev_alloc(block_size * n_ff * 4)?,
            act_buf: dev_alloc(block_size * n_ff * 4)?,
            xq_buf: dev_alloc(inj_chunk.max(max_uniq) * ((max_k + 31) / 32) * 40)?,
            h_out: dev_alloc(block_size * n_embd * 4)?,
            h_gate: dev_alloc(block_size * rank * 4)?,
            uniq_toks_dev: dev_alloc(max_uniq * 4)?,
            uniq_emb: dev_alloc(max_uniq * n_embd * 4)?,
            fac_mid: dev_alloc(max_uniq * fac_hidden * 4)?,
            fac_mid2: dev_alloc(max_uniq * fac_hidden * 4)?,
            pred_f_dev: dev_alloc(max_uniq * rank * 4)?,
            succ_f_dev: dev_alloc(max_uniq * rank * 4)?,
            suffix: SuffixIndex::new(),
            stream,
        })
    }

    pub fn reset(&mut self) {
        self.ctx_len = 0;
        self.suffix.reset();
    }

    pub fn index_prompt(&mut self, prompt: &[i32], first_tok: i32) {
        self.suffix.index_prompt(prompt);
        self.suffix.push(first_tok);
    }

    pub fn observe_tokens(&mut self, toks: &[i32]) {
        self.suffix.extend(toks);
    }

    pub fn propose_suffix(&self, anchor_tok: i32, max_len: usize) -> Option<UBTreeProposal> {
        let cap = max_len.clamp(1, 31);
        let suf = self.suffix.propose(cap)?;
        let n = 1 + suf.len();
        let mut tokens = Vec::with_capacity(n);
        tokens.push(anchor_tok);
        tokens.extend_from_slice(&suf);
        let parents: Vec<i32> = (0..n).map(|i| i as i32 - 1).collect();
        let depths: Vec<i32> = (0..n).map(|i| i as i32).collect();
        let anc: Vec<u64> = (0..n).map(|i| (1u64 << (i + 1)) - 1).collect();
        Some(UBTreeProposal { tokens, parents, depths, anc })
    }

    pub fn inject_context(&mut self, concat_feats: &[f32], pos0: usize, n_tok: usize) -> Result<()> {
        if n_tok == 0 {
            return Ok(());
        }
        let s = self.stream;
        let feat_dim = self.target_layer_ids.len() * self.n_embd;
        let n_embd_i = self.n_embd as i32;
        let mut off = 0usize;
        while off < n_tok {
            let chunk = (n_tok - off).min(256);
            let slice = &concat_feats[off * feat_dim..(off + chunk) * feat_dim];
            let raw = unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, slice.len() * 4) };
            dev_copy_from(&mut self.inj_feats, raw, Some(s))?;
            let pos_ids: Vec<i32> = (0..chunk).map(|i| (pos0 + off + i) as i32).collect();
            let pb = unsafe { std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, chunk * 4) };
            dev_copy_from(&mut self.d_pos, pb, Some(s))?;
            dev_copy_from(&mut self.d_kv_pos, pb, Some(s))?;

            self.fc.matmul(s, self.inj_feats.ptr as *const f32, self.xq_buf.ptr, self.inj_proj.ptr as *mut f32, chunk)?;
            let inj_q8 = matches!(self.layers[0].wk.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
            let inj_fuse_q8 = if inj_q8 && (!cfg!(target_os = "macos") || chunk == 1) && self.n_embd <= 8192 && (self.n_embd & 31) == 0 { 1 } else { 0 };
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(s, self.inj_proj.ptr as *mut f32, std::ptr::null(), std::ptr::null(), self.hidden_norm.ptr as *const f32, self.inj_norm.ptr as *mut f32, self.xq_buf.ptr, n_embd_i, chunk as i32, self.eps, 0.0, inj_fuse_q8);
                if inj_q8 && inj_fuse_q8 == 0 {
                    ops::rad_quantize_q8_1(s, self.inj_norm.ptr as *const f32, self.xq_buf.ptr, n_embd_i, chunk as i32);
                }
            }
            for l in &self.layers {
                l.wk.matmul_prequant(s, self.xq_buf.ptr, self.inj_norm.ptr as *const f32, self.inj_k.ptr as *mut f32, chunk)?;
                l.wv.matmul_prequant(s, self.xq_buf.ptr, self.inj_norm.ptr as *const f32, self.inj_v.ptr as *mut f32, chunk)?;
                let qn_ptr = l.q_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                let kn_ptr = l.k_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                unsafe {
                    ops_ext::rad_llm_qk_norm_rope_kv(
                        s,
                        self.inj_q_dummy.ptr as *mut f32,
                        self.inj_k.ptr as *mut f32,
                        self.inj_v.ptr as *const f32,
                        qn_ptr,
                        kn_ptr,
                        l.k_cache.ptr as *mut u16,
                        l.v_cache.ptr as *mut u16,
                        self.d_pos.ptr as *const i32,
                        self.d_kv_pos.ptr as *const i32,
                        chunk as i32,
                        self.n_head as i32,
                        self.n_head_kv as i32,
                        self.dh as i32,
                        self.dh as i32,
                        self.max_ctx as i32,
                        self.rope_theta,
                        self.eps,
                        1,
                        0.0,
                        1,
                    );
                }
            }
            off += chunk;
        }
        unsafe { rad_hip::hipStreamSynchronize(s) };
        self.ctx_len = pos0 + n_tok;
        Ok(())
    }

    pub fn inject_accepted_path_dev(
        &mut self,
        target: &StandardLlm,
        path: &[i32],
        pos0: usize,
    ) -> Result<()> {
        let n_tok = path.len();
        if n_tok == 0 {
            return Ok(());
        }
        if pos0 + n_tok > self.max_ctx {
            anyhow::bail!("ubtree context overflow: {} + {} > {}", pos0, n_tok, self.max_ctx);
        }
        let s = self.stream;
        let n_embd_i = self.n_embd as i32;
        let n_cap = self.target_layer_ids.len();
        target.gather_tree_cap_feats_to_dev(path, self.inj_feats.ptr as *mut f32, n_cap, s)?;
        let pos_ids: Vec<i32> = (0..n_tok).map(|i| (pos0 + i) as i32).collect();
        let pb = unsafe { std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, n_tok * 4) };
        dev_copy_from(&mut self.d_pos, pb, Some(s))?;
        dev_copy_from(&mut self.d_kv_pos, pb, Some(s))?;
        self.fc.matmul(s, self.inj_feats.ptr as *const f32, self.xq_buf.ptr, self.inj_proj.ptr as *mut f32, n_tok)?;
        let inj_q8 = matches!(self.layers[0].wk.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
        let inj_fuse_q8 = if inj_q8 && (!cfg!(target_os = "macos") || n_tok == 1) && self.n_embd <= 8192 && (self.n_embd & 31) == 0 { 1 } else { 0 };
        unsafe {
            ops_ext::rad_llm_post_res_rmsnorm_q8(s, self.inj_proj.ptr as *mut f32, std::ptr::null(), std::ptr::null(), self.hidden_norm.ptr as *const f32, self.inj_norm.ptr as *mut f32, self.xq_buf.ptr, n_embd_i, n_tok as i32, self.eps, 0.0, inj_fuse_q8);
            if inj_q8 && inj_fuse_q8 == 0 {
                ops::rad_quantize_q8_1(s, self.inj_norm.ptr as *const f32, self.xq_buf.ptr, n_embd_i, n_tok as i32);
            }
        }
        for l in &self.layers {
            l.wk.matmul_prequant(s, self.xq_buf.ptr, self.inj_norm.ptr as *const f32, self.inj_k.ptr as *mut f32, n_tok)?;
            l.wv.matmul_prequant(s, self.xq_buf.ptr, self.inj_norm.ptr as *const f32, self.inj_v.ptr as *mut f32, n_tok)?;
            let qn_ptr = l.q_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
            let kn_ptr = l.k_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
            unsafe {
                ops_ext::rad_llm_qk_norm_rope_kv(
                    s,
                    self.inj_q_dummy.ptr as *mut f32,
                    self.inj_k.ptr as *mut f32,
                    self.inj_v.ptr as *const f32,
                    qn_ptr,
                    kn_ptr,
                    l.k_cache.ptr as *mut u16,
                    l.v_cache.ptr as *mut u16,
                    self.d_pos.ptr as *const i32,
                    self.d_kv_pos.ptr as *const i32,
                    n_tok as i32,
                    self.n_head as i32,
                    self.n_head_kv as i32,
                    self.dh as i32,
                    self.dh as i32,
                    self.max_ctx as i32,
                    self.rope_theta,
                    self.eps,
                    1,
                    0.0,
                    1,
                );
            }
        }
        unsafe { rad_hip::hipStreamSynchronize(s) };
        self.ctx_len = pos0 + n_tok;
        Ok(())
    }

    pub fn draft_tree(
        &mut self,
        anchor_tok: i32,
        target: &mut StandardLlm,
        tree_nodes: usize,
    ) -> Result<UBTreeProposal> {
        let b = self.block_size;
        let depth_count = b - 1;
        let k = self.candidate_k;
        let rank = self.rank;
        let n_embd = self.n_embd;
        let n_embd_i = n_embd as i32;
        let s = self.stream;
        let pos0 = self.ctx_len;

        let mut blk_toks = vec![self.mask_token_id; b];
        blk_toks[0] = anchor_tok;
        let pos_ids: Vec<i32> = (0..b).map(|i| (pos0 + i) as i32).collect();
        let tb = unsafe { std::slice::from_raw_parts(blk_toks.as_ptr() as *const u8, b * 4) };
        let pb = unsafe { std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, b * 4) };
        dev_copy_from(&mut self.d_toks, tb, Some(s))?;
        dev_copy_from(&mut self.d_pos, pb, Some(s))?;
        dev_copy_from(&mut self.d_kv_pos, pb, Some(s))?;

        target.embed_tokens_into_dev_on(s, self.d_toks.ptr as *const i32, self.x.ptr as *mut f32, b)?;
        let can_fuse_q8 = (!cfg!(target_os = "macos") || b == 1) && n_embd <= 8192 && (n_embd & 31) == 0;
        let can_act_q8 = !cfg!(target_os = "macos") && (self.n_ff & 31) == 0;

        for (li, l) in self.layers.iter().enumerate() {
            let attn_q8 = matches!(l.wq.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
            let attn_fuse = if attn_q8 && can_fuse_q8 { 1 } else { 0 };
            let delta_in = if li > 0 { self.proj_out.ptr as *const f32 } else { std::ptr::null() };
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(s, self.x.ptr as *mut f32, delta_in, std::ptr::null(), l.input_norm.ptr as *const f32, self.x_norm.ptr as *mut f32, self.xq_buf.ptr, n_embd_i, b as i32, self.eps, 0.0, attn_fuse);
                if attn_q8 && attn_fuse == 0 {
                    ops::rad_quantize_q8_1(s, self.x_norm.ptr as *const f32, self.xq_buf.ptr, n_embd_i, b as i32);
                }
            }
            l.wq.matmul_prequant(s, self.xq_buf.ptr, self.x_norm.ptr as *const f32, self.q_buf.ptr as *mut f32, b)?;
            l.wk.matmul_prequant(s, self.xq_buf.ptr, self.x_norm.ptr as *const f32, self.k_buf.ptr as *mut f32, b)?;
            l.wv.matmul_prequant(s, self.xq_buf.ptr, self.x_norm.ptr as *const f32, self.v_buf.ptr as *mut f32, b)?;
            let qn_ptr = l.q_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
            let kn_ptr = l.k_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
            unsafe {
                ops_ext::rad_llm_qk_norm_rope_kv(
                    s,
                    self.q_buf.ptr as *mut f32,
                    self.k_buf.ptr as *mut f32,
                    self.v_buf.ptr as *const f32,
                    qn_ptr,
                    kn_ptr,
                    l.k_cache.ptr as *mut u16,
                    l.v_cache.ptr as *mut u16,
                    self.d_pos.ptr as *const i32,
                    self.d_kv_pos.ptr as *const i32,
                    b as i32,
                    self.n_head as i32,
                    self.n_head_kv as i32,
                    self.dh as i32,
                    self.dh as i32,
                    self.max_ctx as i32,
                    self.rope_theta,
                    self.eps,
                    1,
                    0.0,
                    1,
                );
                ops_ext::rad_llm_gqa_tree(
                    s,
                    self.q_buf.ptr as *const f32,
                    l.k_cache.ptr as *const u16,
                    l.v_cache.ptr as *const u16,
                    std::ptr::null(),
                    self.attn_out.ptr as *mut f32,
                    pos0 as i32,
                    b as i32,
                    self.n_head as i32,
                    self.n_head_kv as i32,
                    self.dh as i32,
                    self.max_ctx as i32,
                    0,
                    0.0,
                );
            }
            l.wo.matmul(s, self.attn_out.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
            let ffn_q8 = matches!(l.w_gate.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
            let ffn_fuse = if ffn_q8 && can_fuse_q8 { 1 } else { 0 };
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(s, self.x.ptr as *mut f32, self.proj_out.ptr as *const f32, std::ptr::null(), l.post_attn_norm.ptr as *const f32, self.x_norm.ptr as *mut f32, self.xq_buf.ptr, n_embd_i, b as i32, self.eps, 0.0, ffn_fuse);
                if ffn_q8 && ffn_fuse == 0 {
                    ops::rad_quantize_q8_1(s, self.x_norm.ptr as *const f32, self.xq_buf.ptr, n_embd_i, b as i32);
                }
            }
            l.w_gate.matmul_prequant(s, self.xq_buf.ptr, self.x_norm.ptr as *const f32, self.gate_buf.ptr as *mut f32, b)?;
            l.w_up.matmul_prequant(s, self.xq_buf.ptr, self.x_norm.ptr as *const f32, self.up_buf.ptr as *mut f32, b)?;
            let dn_q8 = matches!(l.w_down.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && can_act_q8;
            unsafe {
                ops_ext::rad_llm_act_mul_q8(
                    s,
                    self.gate_buf.ptr as *const f32,
                    self.up_buf.ptr as *const f32,
                    self.act_buf.ptr as *mut f32,
                    self.xq_buf.ptr,
                    self.n_ff as i32,
                    b as i32,
                    0,
                    if dn_q8 { 1 } else { 0 },
                );
            }
            if dn_q8 {
                l.w_down.matmul_prequant(s, self.xq_buf.ptr, self.act_buf.ptr as *const f32, self.proj_out.ptr as *mut f32, b)?;
            } else {
                l.w_down.matmul(s, self.act_buf.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
            }
        }

        let final_delta = if !self.layers.is_empty() { self.proj_out.ptr as *const f32 } else { std::ptr::null() };
        unsafe {
            ops_ext::rad_llm_post_res_rmsnorm_q8(s, self.x.ptr as *mut f32, final_delta, std::ptr::null(), self.output_norm.ptr as *const f32, self.h_out.ptr as *mut f32, std::ptr::null_mut(), n_embd_i, b as i32, self.eps, 0.0, 0);
        }
        let h_pred_ptr = unsafe { (self.h_out.ptr as *const f32).add(n_embd) };
        self.sel_hidden_proj.matmul(s, h_pred_ptr, self.xq_buf.ptr, self.h_gate.ptr as *mut f32, depth_count)?;
        unsafe { rad_hip::hipStreamSynchronize(s) };

        let (unary_vals_64, cand_ids_64) = target.lm_head_topk64_dev(h_pred_ptr, depth_count)?;
        let mut gate_host = vec![0.0f32; depth_count * rank];
        let gb = unsafe { std::slice::from_raw_parts_mut(gate_host.as_mut_ptr() as *mut u8, gate_host.len() * 4) };
        dev_copy_to_host(&self.h_gate, gb)?;

        let mut uniq_map: HashMap<i32, usize> = HashMap::with_capacity(depth_count * k + 1);
        let mut uniq_ids: Vec<i32> = Vec::with_capacity(depth_count * k + 1);
        uniq_map.insert(anchor_tok, 0);
        uniq_ids.push(anchor_tok);
        for d in 0..depth_count {
            for c in 0..k {
                let id = cand_ids_64[d * 64 + c];
                if !uniq_map.contains_key(&id) {
                    let idx = uniq_ids.len();
                    uniq_map.insert(id, idx);
                    uniq_ids.push(id);
                }
            }
        }
        let u_cnt = uniq_ids.len();
        let ub = unsafe { std::slice::from_raw_parts(uniq_ids.as_ptr() as *const u8, u_cnt * 4) };
        dev_copy_from(&mut self.uniq_toks_dev, ub, Some(s))?;
        target.embed_tokens_into_dev_on(s, self.uniq_toks_dev.ptr as *const i32, self.uniq_emb.ptr as *mut f32, u_cnt)?;

        let fac_h = self.pred_in.n_out;
        let share_q8 = matches!(self.pred_in.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
            && matches!(self.succ_in.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
        if share_q8 {
            unsafe { ops::rad_quantize_q8_1(s, self.uniq_emb.ptr as *const f32, self.xq_buf.ptr, n_embd_i, u_cnt as i32); }
            self.pred_in.matmul_prequant(s, self.xq_buf.ptr, self.uniq_emb.ptr as *const f32, self.fac_mid.ptr as *mut f32, u_cnt)?;
            self.succ_in.matmul_prequant(s, self.xq_buf.ptr, self.uniq_emb.ptr as *const f32, self.fac_mid2.ptr as *mut f32, u_cnt)?;
            unsafe {
                ops_ext::rad_llm_silu(s, self.fac_mid.ptr as *mut f32, (u_cnt * fac_h) as i32);
                ops_ext::rad_llm_silu(s, self.fac_mid2.ptr as *mut f32, (u_cnt * fac_h) as i32);
            }
            self.pred_out.matmul(s, self.fac_mid.ptr as *const f32, self.xq_buf.ptr, self.pred_f_dev.ptr as *mut f32, u_cnt)?;
            self.succ_out.matmul(s, self.fac_mid2.ptr as *const f32, self.xq_buf.ptr, self.succ_f_dev.ptr as *mut f32, u_cnt)?;
        } else {
            self.pred_in.matmul(s, self.uniq_emb.ptr as *const f32, self.xq_buf.ptr, self.fac_mid.ptr as *mut f32, u_cnt)?;
            unsafe { ops_ext::rad_llm_silu(s, self.fac_mid.ptr as *mut f32, (u_cnt * fac_h) as i32); }
            self.pred_out.matmul(s, self.fac_mid.ptr as *const f32, self.xq_buf.ptr, self.pred_f_dev.ptr as *mut f32, u_cnt)?;

            self.succ_in.matmul(s, self.uniq_emb.ptr as *const f32, self.xq_buf.ptr, self.fac_mid.ptr as *mut f32, u_cnt)?;
            unsafe { ops_ext::rad_llm_silu(s, self.fac_mid.ptr as *mut f32, (u_cnt * fac_h) as i32); }
            self.succ_out.matmul(s, self.fac_mid.ptr as *const f32, self.xq_buf.ptr, self.succ_f_dev.ptr as *mut f32, u_cnt)?;
        }
        unsafe { rad_hip::hipStreamSynchronize(s) };

        let mut pred_f = vec![0.0f32; u_cnt * rank];
        let mut succ_f = vec![0.0f32; u_cnt * rank];
        let pfb = unsafe { std::slice::from_raw_parts_mut(pred_f.as_mut_ptr() as *mut u8, pred_f.len() * 4) };
        let sfb = unsafe { std::slice::from_raw_parts_mut(succ_f.as_mut_ptr() as *mut u8, succ_f.len() * 4) };
        dev_copy_to_host(&self.pred_f_dev, pfb)?;
        dev_copy_to_host(&self.succ_f_dev, sfb)?;

        let budget = tree_nodes.clamp(2, 64) - 1;
        let width = self.supertree_width.clamp(1, k);
        let mut tokens: Vec<i32> = vec![anchor_tok];
        let mut parents: Vec<i32> = vec![-1];
        let mut depths: Vec<i32> = vec![0];
        let mut path_scores: Vec<f32> = vec![0.0f32];
        let mut frontier: Vec<usize> = vec![0];
        let mut state_vec = vec![0.0f32; rank];
        let mut row_logits = vec![0.0f32; k];

        for d in 0..depth_count {
            if frontier.is_empty() {
                break;
            }
            let alpha = self.alpha_scales.get(d).copied().unwrap_or(1.0);
            let lam = self.lam_scales.get(d).copied().unwrap_or(1.0);
            let g_row = &gate_host[d * rank..(d + 1) * rank];
            let mut expanded: Vec<(f32, usize, usize)> = Vec::with_capacity(frontier.len() * k);

            for (fi, &pnode) in frontier.iter().enumerate() {
                let ptok = tokens[pnode];
                let pu = uniq_map[&ptok];
                let pf = &pred_f[pu * rank..(pu + 1) * rank];
                for r in 0..rank {
                    state_vec[r] = g_row[r] * pf[r];
                }
                let mut mx = f32::NEG_INFINITY;
                for c in 0..k {
                    let cid = cand_ids_64[d * 64 + c];
                    let cu = uniq_map[&cid];
                    let sf = &succ_f[cu * rank..(cu + 1) * rank];
                    let mut d0 = 0.0f32;
                    let mut d1 = 0.0f32;
                    let mut d2 = 0.0f32;
                    let mut d3 = 0.0f32;
                    let chunks = rank & !3;
                    let mut r = 0usize;
                    while r < chunks {
                        d0 += state_vec[r] * sf[r];
                        d1 += state_vec[r + 1] * sf[r + 1];
                        d2 += state_vec[r + 2] * sf[r + 2];
                        d3 += state_vec[r + 3] * sf[r + 3];
                        r += 4;
                    }
                    let mut dot = (d0 + d1) + (d2 + d3);
                    while r < rank {
                        dot += state_vec[r] * sf[r];
                        r += 1;
                    }
                    let sc = alpha * unary_vals_64[d * 64 + c] + lam * dot;
                    row_logits[c] = sc;
                    if sc > mx {
                        mx = sc;
                    }
                }
                let mut se = 0.0f32;
                for c in 0..k {
                    se += (row_logits[c] - mx).exp();
                }
                let lse = mx + se.max(1e-30).ln();
                let base_sc = path_scores[pnode];
                for c in 0..k {
                    expanded.push((base_sc + (row_logits[c] - lse), fi, c));
                }
            }
            expanded.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| (a.1 * k + a.2).cmp(&(b.1 * k + b.2))));
            let take = width.min(expanded.len());
            let mut next_frontier = Vec::with_capacity(take);
            for &(sc, fi, c) in &expanded[..take] {
                let pnode = frontier[fi];
                tokens.push(cand_ids_64[d * 64 + c]);
                parents.push(pnode as i32);
                depths.push((d + 1) as i32);
                path_scores.push(sc);
                next_frontier.push(tokens.len() - 1);
            }
            frontier = next_frontier;
        }

        if tokens.len() - 1 > budget {
            let mut order: Vec<usize> = (1..tokens.len()).collect();
            order.sort_by(|&a, &b| {
                let sa = path_scores[a] + self.depth_bonus * (depths[a] as f32);
                let sb = path_scores[b] + self.depth_bonus * (depths[b] as f32);
                sb.total_cmp(&sa).then_with(|| a.cmp(&b))
            });
            order.truncate(budget);
            order.sort_unstable();
            let mut remap = vec![-1i32; tokens.len()];
            remap[0] = 0;
            for (new_i, &old_i) in order.iter().enumerate() {
                remap[old_i] = (new_i + 1) as i32;
            }
            let mut n_toks = Vec::with_capacity(budget + 1);
            let mut n_pars = Vec::with_capacity(budget + 1);
            let mut n_deps = Vec::with_capacity(budget + 1);
            n_toks.push(tokens[0]);
            n_pars.push(-1);
            n_deps.push(0);
            for &old_i in &order {
                n_toks.push(tokens[old_i]);
                n_pars.push(remap[parents[old_i] as usize]);
                n_deps.push(depths[old_i]);
            }
            tokens = n_toks;
            parents = n_pars;
            depths = n_deps;
        }

        let n = tokens.len();
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
        for i in 1..n {
            children[parents[i] as usize].push(i);
        }
        let mut dfs_order: Vec<usize> = Vec::with_capacity(n);
        let mut stack: Vec<usize> = Vec::with_capacity(n);
        stack.push(0);
        while let Some(u) = stack.pop() {
            dfs_order.push(u);
            for &ch in children[u].iter().rev() {
                stack.push(ch);
            }
        }
        let mut remap = vec![0usize; n];
        for (new_i, &old_i) in dfs_order.iter().enumerate() {
            remap[old_i] = new_i;
        }
        let mut d_toks = Vec::with_capacity(n);
        let mut d_pars = Vec::with_capacity(n);
        let mut d_deps = Vec::with_capacity(n);
        for &old_i in &dfs_order {
            d_toks.push(tokens[old_i]);
            d_pars.push(if parents[old_i] < 0 { -1 } else { remap[parents[old_i] as usize] as i32 });
            d_deps.push(depths[old_i]);
        }
        tokens = d_toks;
        parents = d_pars;
        depths = d_deps;

        let mut anc = vec![0u64; n];
        anc[0] = 1u64;
        for i in 1..n {
            let p = parents[i] as usize;
            anc[i] = anc[p] | (1u64 << (i as u32));
        }
        Ok(UBTreeProposal { tokens, parents, depths, anc })
    }
}
