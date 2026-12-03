use anyhow::Result;
use rad_hip::{DevBuf, HipStream};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use crate::arch::ops_ext;
use crate::arch::standard::StandardLlm;
use crate::ops;
use crate::weights::{dev_alloc, dev_copy_from, GpuLinear, LinearFormat, WeightSource};

pub struct SuffixIndex {
    tokens: Vec<i32>,
    prompt_len: usize,
    map4: HashMap<[i32; 4], usize>,
    map3: HashMap<[i32; 3], usize>,
}

impl SuffixIndex {
    pub fn new() -> Self {
        Self {
            tokens: Vec::new(),
            prompt_len: 0,
            map4: HashMap::new(),
            map3: HashMap::new(),
        }
    }

    pub fn reset(&mut self) {
        self.tokens.clear();
        self.prompt_len = 0;
        self.map4.clear();
        self.map3.clear();
    }

    pub fn index_prompt(&mut self, prompt: &[i32]) {
        self.reset();
        self.tokens.extend_from_slice(prompt);
        self.prompt_len = prompt.len();
        for i in 3..prompt.len() {
            let k4 = [prompt[i - 3], prompt[i - 2], prompt[i - 1], prompt[i]];
            self.map4.entry(k4).or_insert(i + 1);
        }
        for i in 2..prompt.len() {
            let k3 = [prompt[i - 2], prompt[i - 1], prompt[i]];
            self.map3.entry(k3).or_insert(i + 1);
        }
    }

    pub fn push(&mut self, tok: i32) {
        self.tokens.push(tok);
        let n = self.tokens.len();
        if n >= self.prompt_len + 12 {
            let i = n - 8;
            let k4 = [self.tokens[i - 3], self.tokens[i - 2], self.tokens[i - 1], self.tokens[i]];
            self.map4.entry(k4).or_insert(i + 1);
        }
    }

    pub fn extend(&mut self, toks: &[i32]) {
        for &t in toks {
            self.push(t);
        }
    }

    pub fn propose(&self, max_len: usize) -> Option<Vec<i32>> {
        let n = self.tokens.len();
        if n < 6 || max_len == 0 {
            return None;
        }
        if n >= 4 {
            let k4 = [self.tokens[n - 4], self.tokens[n - 3], self.tokens[n - 2], self.tokens[n - 1]];
            if let Some(&pos) = self.map4.get(&k4) {
                let end_limit = if pos < self.prompt_len { self.prompt_len } else { n };
                if pos < end_limit && end_limit - pos >= 2 {
                    let avail = (end_limit - pos).min(max_len);
                    return Some(self.tokens[pos..pos + avail].to_vec());
                }
            }
        }
        let k3 = [self.tokens[n - 3], self.tokens[n - 2], self.tokens[n - 1]];
        if let Some(&pos) = self.map3.get(&k3) {
            let end_limit = if pos < self.prompt_len { self.prompt_len } else { n };
            if pos < end_limit && end_limit - pos >= 3 {
                let avail = (end_limit - pos).min(max_len);
                return Some(self.tokens[pos..pos + avail].to_vec());
            }
        }
        None
    }
}

pub struct QwenMtpDrafter {
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub dh: usize,
    pub n_ff: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub rope_neox: i32,
    pub eps: f32,
    pub norm_offset: f32,
    pub q_has_gate: bool,
    pub max_ctx: usize,
    pub max_batch: usize,
    pub default_depth: usize,
    pub mtp_pos: usize,
    pre_fc_norm_emb: DevBuf,
    pre_fc_norm_hid: DevBuf,
    fc: GpuLinear,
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
    out_norm: DevBuf,
    draft_lm_q4: Option<GpuLinear>,
    k_cache: DevBuf,
    v_cache: DevBuf,
    d_toks: DevBuf,
    d_pos: DevBuf,
    d_kv_pos: DevBuf,
    emb_buf: DevBuf,
    concat_buf: DevBuf,
    h_buf: DevBuf,
    norm_buf: DevBuf,
    q_full_buf: DevBuf,
    q_buf: DevBuf,
    gate_q_buf: DevBuf,
    k_buf: DevBuf,
    v_buf: DevBuf,
    attn_out: DevBuf,
    proj_out: DevBuf,
    gate_buf: DevBuf,
    up_buf: DevBuf,
    act_buf: DevBuf,
    xq_buf: DevBuf,
    h_chain: DevBuf,
    suffix: SuffixIndex,
    stream: HipStream,
}

unsafe impl Send for QwenMtpDrafter {}

fn resolve_mtp_path(path: &Path) -> PathBuf {
    if path.is_file() {
        return path.to_path_buf();
    }
    let cand = path.join("model_mtp.safetensors");
    if cand.is_file() {
        return cand;
    }
    path.to_path_buf()
}

impl QwenMtpDrafter {
    pub fn load(path: &Path, target: &StandardLlm, prefer_q4: bool) -> Result<Self> {
        let resolved = resolve_mtp_path(path);
        let src = WeightSource::open(&resolved)?;
        let is_gguf = src.is_gguf();
        let lin_fmt = if prefer_q4 { LinearFormat::Q4_0 } else { LinearFormat::Q8_0 };
        let norm_offset = if is_gguf { target.cfg.norm_weight_offset } else { 1.0f32 };

        let pre_fc_norm_emb = src.load_f32_dev_first(&[
            "mtp.pre_fc_norm_embedding.weight",
            "pre_fc_norm_embedding.weight",
        ])?;
        let pre_fc_norm_hid = src.load_f32_dev_first(&[
            "mtp.pre_fc_norm_hidden.weight",
            "pre_fc_norm_hidden.weight",
        ])?;
        let fc_name = src
            .first_existing(&["mtp.fc.weight", "fc.weight"])
            .ok_or_else(|| anyhow::anyhow!("missing mtp.fc.weight in {}", resolved.display()))?;
        let fc = src.load_linear_gpu(fc_name, None, lin_fmt)?;
        let input_norm = src.load_f32_dev_first(&[
            "mtp.layers.0.input_layernorm.weight",
            "layers.0.input_layernorm.weight",
        ])?;
        let post_attn_norm = src.load_f32_dev_first(&[
            "mtp.layers.0.post_attention_layernorm.weight",
            "layers.0.post_attention_layernorm.weight",
        ])?;
        let q_norm = src
            .load_f32_dev_first(&[
                "mtp.layers.0.self_attn.q_norm.weight",
                "layers.0.self_attn.q_norm.weight",
            ])
            .ok();
        let k_norm = src
            .load_f32_dev_first(&[
                "mtp.layers.0.self_attn.k_norm.weight",
                "layers.0.self_attn.k_norm.weight",
            ])
            .ok();
        let wq_name = src
            .first_existing(&["mtp.layers.0.self_attn.q_proj.weight", "layers.0.self_attn.q_proj.weight"])
            .ok_or_else(|| anyhow::anyhow!("missing mtp q_proj"))?;
        let wk_name = src
            .first_existing(&["mtp.layers.0.self_attn.k_proj.weight", "layers.0.self_attn.k_proj.weight"])
            .ok_or_else(|| anyhow::anyhow!("missing mtp k_proj"))?;
        let wv_name = src
            .first_existing(&["mtp.layers.0.self_attn.v_proj.weight", "layers.0.self_attn.v_proj.weight"])
            .ok_or_else(|| anyhow::anyhow!("missing mtp v_proj"))?;
        let wo_name = src
            .first_existing(&["mtp.layers.0.self_attn.o_proj.weight", "layers.0.self_attn.o_proj.weight"])
            .ok_or_else(|| anyhow::anyhow!("missing mtp o_proj"))?;
        let wg_name = src
            .first_existing(&["mtp.layers.0.mlp.gate_proj.weight", "layers.0.mlp.gate_proj.weight"])
            .ok_or_else(|| anyhow::anyhow!("missing mtp mlp.gate_proj (dense MTP required)"))?;
        let wu_name = src
            .first_existing(&["mtp.layers.0.mlp.up_proj.weight", "layers.0.mlp.up_proj.weight"])
            .ok_or_else(|| anyhow::anyhow!("missing mtp mlp.up_proj"))?;
        let wd_name = src
            .first_existing(&["mtp.layers.0.mlp.down_proj.weight", "layers.0.mlp.down_proj.weight"])
            .ok_or_else(|| anyhow::anyhow!("missing mtp mlp.down_proj"))?;

        let wq = src.load_linear_gpu(wq_name, None, lin_fmt)?;
        let wk = src.load_linear_gpu(wk_name, None, lin_fmt)?;
        let wv = src.load_linear_gpu(wv_name, None, lin_fmt)?;
        let wo = src.load_linear_gpu(wo_name, None, lin_fmt)?;
        let w_gate = src.load_linear_gpu(wg_name, None, lin_fmt)?;
        let w_up = src.load_linear_gpu(wu_name, None, lin_fmt)?;
        let w_down = src.load_linear_gpu(wd_name, None, lin_fmt)?;
        let out_norm = src.load_f32_dev_first(&["mtp.norm.weight", "norm.weight"])?;

        let n_embd = target.cfg.n_embd;
        let n_head = target.cfg.n_head;
        let n_head_kv = target.cfg.n_head_kv;
        let dh = target.cfg.head_dim;
        let n_ff = w_gate.n_out;
        let q_dim = n_head * dh;
        let kv_dim = n_head_kv * dh;
        let q_has_gate = wq.n_out == q_dim * 2;
        let max_ctx = target.max_ctx;
        let max_batch = target.max_batch.min(512).max(64);
        let kv_bytes = max_ctx * kv_dim * 2;
        let mut k_cache = dev_alloc(kv_bytes)?;
        let mut v_cache = dev_alloc(kv_bytes)?;
        let _ = k_cache.zero();
        let _ = v_cache.zero();

        let max_k = (2 * n_embd).max(n_ff).max(q_dim);
        let xq_bytes = max_batch * (max_k / 32 + 1) * 40;
        let default_depth = std::env::var("RAD_MTP_DEPTH")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(4)
            .clamp(1, 12);
        let use_q4_lm = prefer_q4 && std::env::var("RAD_MTP_LM_Q8").map(|v| v != "1").unwrap_or(true);
        let draft_lm_q4 = if use_q4_lm {
            target.build_q4_draft_lm_head().ok().flatten()
        } else {
            None
        };

        Ok(Self {
            n_embd,
            n_head,
            n_head_kv,
            dh,
            n_ff,
            rope_dim: target.cfg.rope_dim,
            rope_theta: target.cfg.rope_theta,
            rope_neox: if target.cfg.rope_neox { 1 } else { 0 },
            eps: target.cfg.rms_eps,
            norm_offset,
            q_has_gate,
            max_ctx,
            max_batch,
            default_depth,
            mtp_pos: 0,
            pre_fc_norm_emb,
            pre_fc_norm_hid,
            fc,
            input_norm,
            post_attn_norm,
            q_norm,
            k_norm,
            wq,
            wk,
            wv,
            wo,
            w_gate,
            w_up,
            w_down,
            out_norm,
            draft_lm_q4,
            k_cache,
            v_cache,
            d_toks: dev_alloc(max_batch * 4)?,
            d_pos: dev_alloc(max_batch * 4)?,
            d_kv_pos: dev_alloc(max_batch * 4)?,
            emb_buf: dev_alloc(max_batch * n_embd * 4)?,
            concat_buf: dev_alloc(max_batch * 2 * n_embd * 4)?,
            h_buf: dev_alloc(max_batch * n_embd * 4)?,
            norm_buf: dev_alloc(max_batch * n_embd * 4)?,
            q_full_buf: dev_alloc(max_batch * q_dim * 2 * 4)?,
            q_buf: dev_alloc(max_batch * q_dim * 4)?,
            gate_q_buf: dev_alloc(max_batch * q_dim * 4)?,
            k_buf: dev_alloc(max_batch * kv_dim * 4)?,
            v_buf: dev_alloc(max_batch * kv_dim * 4)?,
            attn_out: dev_alloc(max_batch * q_dim * 4)?,
            proj_out: dev_alloc(max_batch * n_embd * 4)?,
            gate_buf: dev_alloc(max_batch * n_ff * 4)?,
            up_buf: dev_alloc(max_batch * n_ff * 4)?,
            act_buf: dev_alloc(max_batch * n_ff * 4)?,
            xq_buf: dev_alloc(xq_bytes)?,
            h_chain: dev_alloc(n_embd * 4)?,
            suffix: SuffixIndex::new(),
            stream: target.stream_handle(),
        })
    }

    pub fn reset(&mut self) {
        self.mtp_pos = 0;
        self.suffix.reset();
    }

    pub fn observe_tokens(&mut self, toks: &[i32]) {
        self.suffix.extend(toks);
    }

    pub fn propose_suffix(&self, max_len: usize) -> Option<Vec<i32>> {
        if std::env::var("RAD_MTP_NO_SUFFIX").map(|v| v == "1").unwrap_or(false) {
            return None;
        }
        self.suffix.propose(max_len)
    }

    fn forward_batch_dev(
        &mut self,
        target: &StandardLlm,
        toks: &[i32],
        hid_ptr: *const f32,
        pos0: usize,
    ) -> Result<()> {
        let b = toks.len();
        if b == 0 || b > self.max_batch || pos0 + b > self.max_ctx {
            anyhow::bail!("mtp forward_batch_dev out of bounds b={b} pos0={pos0}");
        }
        let s = self.stream;
        let pos_ids: Vec<i32> = (0..b).map(|i| (pos0 + i) as i32).collect();
        let tb = unsafe { std::slice::from_raw_parts(toks.as_ptr() as *const u8, b * 4) };
        let pb = unsafe { std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, b * 4) };
        dev_copy_from(&mut self.d_toks, tb, Some(s))?;
        dev_copy_from(&mut self.d_pos, pb, Some(s))?;
        dev_copy_from(&mut self.d_kv_pos, pb, Some(s))?;

        target.embed_tokens_into_dev_on(s, self.d_toks.ptr as *const i32, self.emb_buf.ptr as *mut f32, b)?;
        unsafe {
            ops_ext::rad_llm_mtp_pre_fc(
                s,
                self.emb_buf.ptr as *const f32,
                hid_ptr,
                self.pre_fc_norm_emb.ptr as *const f32,
                self.pre_fc_norm_hid.ptr as *const f32,
                self.concat_buf.ptr as *mut f32,
                self.n_embd as i32,
                b as i32,
                self.eps,
                self.norm_offset,
            );
        }
        self.fc.matmul(s, self.concat_buf.ptr as *const f32, self.xq_buf.ptr, self.h_buf.ptr as *mut f32, b)?;

        let n_embd_i = self.n_embd as i32;
        unsafe {
            ops_ext::rad_llm_rmsnorm(
                s,
                self.h_buf.ptr as *const f32,
                self.input_norm.ptr as *const f32,
                self.norm_buf.ptr as *mut f32,
                n_embd_i,
                b as i32,
                self.eps,
                self.norm_offset,
            );
            ops::rad_quantize_q8_1(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, n_embd_i, b as i32);
        }
        let q_dst = if self.q_has_gate { self.q_full_buf.ptr as *mut f32 } else { self.q_buf.ptr as *mut f32 };
        self.wq.matmul_prequant(s, self.xq_buf.ptr, self.norm_buf.ptr as *const f32, q_dst, b)?;
        self.wk.matmul_prequant(s, self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.k_buf.ptr as *mut f32, b)?;
        self.wv.matmul_prequant(s, self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.v_buf.ptr as *mut f32, b)?;
        if self.q_has_gate {
            unsafe {
                ops_ext::rad_llm_q_gate_split(
                    s,
                    self.q_full_buf.ptr as *const f32,
                    self.q_buf.ptr as *mut f32,
                    self.gate_q_buf.ptr as *mut f32,
                    self.n_head as i32,
                    self.dh as i32,
                    b as i32,
                );
            }
        }
        let qn_ptr = self.q_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
        let kn_ptr = self.k_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
        unsafe {
            ops_ext::rad_llm_qk_norm_rope_kv(
                s,
                self.q_buf.ptr as *mut f32,
                self.k_buf.ptr as *mut f32,
                self.v_buf.ptr as *const f32,
                qn_ptr,
                kn_ptr,
                self.k_cache.ptr as *mut u16,
                self.v_cache.ptr as *mut u16,
                self.d_pos.ptr as *const i32,
                self.d_kv_pos.ptr as *const i32,
                b as i32,
                self.n_head as i32,
                self.n_head_kv as i32,
                self.dh as i32,
                self.rope_dim as i32,
                self.max_ctx as i32,
                self.rope_theta,
                self.eps,
                self.rope_neox,
                self.norm_offset,
                1,
            );
            if b == 1 {
                ops_ext::rad_llm_gqa_decode(
                    s,
                    self.q_buf.ptr as *const f32,
                    self.k_cache.ptr as *const u16,
                    self.v_cache.ptr as *const u16,
                    self.attn_out.ptr as *mut f32,
                    pos0 as i32,
                    self.n_head as i32,
                    self.n_head_kv as i32,
                    self.dh as i32,
                    self.max_ctx as i32,
                    0,
                    0.0,
                );
            } else {
                ops_ext::rad_llm_gqa_prefill(
                    s,
                    self.q_buf.ptr as *const f32,
                    self.k_cache.ptr as *const u16,
                    self.v_cache.ptr as *const u16,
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
                    0,
                );
            }
            if self.q_has_gate {
                ops_ext::rad_llm_elem_gate_mul(
                    s,
                    self.attn_out.ptr as *mut f32,
                    self.gate_q_buf.ptr as *const f32,
                    (self.n_head * self.dh) as i32,
                    b as i32,
                );
            }
        }
        self.wo.matmul(s, self.attn_out.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
        unsafe {
            ops_ext::rad_llm_res_add_batch(s, self.h_buf.ptr as *mut f32, self.proj_out.ptr as *const f32, n_embd_i, b as i32);
            ops_ext::rad_llm_rmsnorm(
                s,
                self.h_buf.ptr as *const f32,
                self.post_attn_norm.ptr as *const f32,
                self.norm_buf.ptr as *mut f32,
                n_embd_i,
                b as i32,
                self.eps,
                self.norm_offset,
            );
            ops::rad_quantize_q8_1(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, n_embd_i, b as i32);
        }
        self.w_gate.matmul_prequant(s, self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.gate_buf.ptr as *mut f32, b)?;
        self.w_up.matmul_prequant(s, self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.up_buf.ptr as *mut f32, b)?;
        let dn_q8 = if matches!(self.w_down.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) { 1 } else { 0 };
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
                dn_q8,
            );
        }
        if dn_q8 != 0 {
            self.w_down.matmul_prequant(s, self.xq_buf.ptr, self.act_buf.ptr as *const f32, self.proj_out.ptr as *mut f32, b)?;
        } else {
            self.w_down.matmul(s, self.act_buf.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
        }
        unsafe {
            ops_ext::rad_llm_res_add_batch(s, self.h_buf.ptr as *mut f32, self.proj_out.ptr as *const f32, n_embd_i, b as i32);
        }
        Ok(())
    }

    pub fn prefill_from_target(
        &mut self,
        target: &mut StandardLlm,
        prompt: &[i32],
        first_tok: i32,
        d_hiddens: &DevBuf,
    ) -> Result<()> {
        self.reset();
        self.suffix.index_prompt(prompt);
        self.suffix.push(first_tok);
        let p = prompt.len();
        if p == 0 {
            return Ok(());
        }
        let mut shifted = Vec::with_capacity(p);
        shifted.extend_from_slice(&prompt[1..]);
        shifted.push(first_tok);
        let mut off = 0usize;
        while off < p {
            let chunk = (p - off).min(self.max_batch);
            let h_ptr = unsafe { (d_hiddens.ptr as *const f32).add(off * self.n_embd) };
            self.forward_batch_dev(target, &shifted[off..off + chunk], h_ptr, off)?;
            off += chunk;
        }
        let last_chunk = ((p - 1) % self.max_batch) + 1;
        unsafe {
            let last_h = (self.h_buf.ptr as *const f32).add((last_chunk - 1) * self.n_embd) as *const core::ffi::c_void;
            rad_hip::hipMemcpyAsync(self.h_chain.ptr, last_h, self.n_embd * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, self.stream);
        }
        self.mtp_pos = p;
        Ok(())
    }

    pub fn sync_and_draft_chain(
        &mut self,
        target: &mut StandardLlm,
        accepted_next_toks: &[i32],
        d_accepted_hiddens: *const f32,
        pos_start: usize,
        depth: usize,
        sample_cfg: Option<(f32, i32, f32, f32, u64)>,
    ) -> Result<Vec<i32>> {
        let s = self.stream;
        let n_embd = self.n_embd;
        let n_embd_i = n_embd as i32;
        if !accepted_next_toks.is_empty() {
            self.forward_batch_dev(target, accepted_next_toks, d_accepted_hiddens, pos_start)?;
            let last_idx = accepted_next_toks.len() - 1;
            unsafe {
                let src = (self.h_buf.ptr as *const f32).add(last_idx * n_embd) as *const core::ffi::c_void;
                rad_hip::hipMemcpyAsync(self.h_chain.ptr, src, n_embd * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
            }
            self.mtp_pos = pos_start + accepted_next_toks.len();
        }
        let mut drafts = Vec::with_capacity(depth);
        let mut step_pos = self.mtp_pos;
        for d in 0..depth {
            if step_pos >= self.max_ctx {
                break;
            }
            unsafe {
                ops_ext::rad_llm_rmsnorm(
                    s,
                    self.h_chain.ptr as *const f32,
                    self.out_norm.ptr as *const f32,
                    self.norm_buf.ptr as *mut f32,
                    n_embd_i,
                    1,
                    self.eps,
                    self.norm_offset,
                );
            }
            let step_cfg = sample_cfg.map(|(t, k, p, mp, sd)| (t, k, p, mp, sd.wrapping_add(d as u64 + 1)));
            let next_tok = if let Some(ref q4h) = self.draft_lm_q4 {
                target.lm_head_sample_with_q4(q4h, self.norm_buf.ptr as *const f32, 1, step_cfg)?[0]
            } else {
                target.lm_head_sample_dev(self.norm_buf.ptr as *const f32, 1, step_cfg)?[0]
            };
            drafts.push(next_tok);
            if target.is_eos(next_tok) || d + 1 >= depth || step_pos + 1 >= self.max_ctx {
                break;
            }
            self.forward_batch_dev(target, &[next_tok], self.h_chain.ptr as *const f32, step_pos)?;
            unsafe {
                rad_hip::hipMemcpyAsync(self.h_chain.ptr, self.h_buf.ptr, n_embd * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
            }
            step_pos += 1;
        }
        Ok(drafts)
    }
}
