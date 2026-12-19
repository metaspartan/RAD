use anyhow::Result;
use rad_hip::{DevBuf, HipStream};
use crate::arch::config::LlmConfig;
use crate::arch::ops_ext;
use crate::weights::{dev_alloc, GpuLinear, LinearFormat, WeightSource};

pub const QSA_RAW_RING: usize = 16384;

pub struct QsaLayerWeights {
    pub wq: GpuLinear,
    pub wk: GpuLinear,
    pub q_norm: DevBuf,
    pub k_norm: DevBuf,
}

pub struct QsaKvLayer {
    pub k_raw: DevBuf,
    pub k_pool: DevBuf,
    pub max_ctx: usize,
}

pub struct QsaState {
    pub n_idx_h: usize,
    pub idx_dim: usize,
    pub kpool: usize,
    pub top_k_blocks: usize,
    pub max_ctx: usize,
    pub pool_cap: usize,
    pub layers: Vec<Option<QsaLayerWeights>>,
    pub kv: Vec<Option<QsaKvLayer>>,
    pub q_f32: DevBuf,
    pub k_f32: DevBuf,
    pub q_f16: DevBuf,
    pub top_blocks: DevBuf,
    pub n_sel: DevBuf,
}

impl QsaLayerWeights {
    pub fn try_load_gguf(src: &WeightSource, prefix: &str, cfg: &LlmConfig) -> Result<Option<Self>> {
        let qn = format!("{prefix}.indexer.q_proj.weight");
        let kn = format!("{prefix}.indexer.k_proj.weight");
        let qnw = format!("{prefix}.indexer.q_norm.weight");
        let knw = format!("{prefix}.indexer.k_norm.weight");
        if !src.has_tensor(&qn) || !src.has_tensor(&kn) || !src.has_tensor(&qnw) || !src.has_tensor(&knw) {
            return Ok(None);
        }
        let wq = src.load_linear_gpu(&qn, None, LinearFormat::Q8_0)?;
        let wk = src.load_linear_gpu(&kn, None, LinearFormat::Q8_0)?;
        let q_norm = src.load_f32_dev(&qnw)?;
        let k_norm = src.load_f32_dev(&knw)?;
        let _ = cfg;
        Ok(Some(Self { wq, wk, q_norm, k_norm }))
    }

    pub fn try_load_hf(src: &WeightSource, prefix: &str, cfg: &LlmConfig) -> Result<Option<Self>> {
        let qnw = if src.has_tensor(&format!("{prefix}.self_attn.indexer.q_norm.weight")) {
            format!("{prefix}.self_attn.indexer.q_norm.weight")
        } else if src.has_tensor(&format!("{prefix}.self_attn.indexer.q_layernorm.weight")) {
            format!("{prefix}.self_attn.indexer.q_layernorm.weight")
        } else {
            return Ok(None);
        };
        let knw = if src.has_tensor(&format!("{prefix}.self_attn.indexer.k_norm.weight")) {
            format!("{prefix}.self_attn.indexer.k_norm.weight")
        } else if src.has_tensor(&format!("{prefix}.self_attn.indexer.k_layernorm.weight")) {
            format!("{prefix}.self_attn.indexer.k_layernorm.weight")
        } else {
            return Ok(None);
        };
        let qn = format!("{prefix}.self_attn.indexer.q_proj.weight");
        let kn = format!("{prefix}.self_attn.indexer.k_proj.weight");
        let qkn = format!("{prefix}.self_attn.indexer.index_qk_proj.weight");
        let (wq, wk) = if src.has_tensor(&qn) && src.has_tensor(&kn) {
            (
                src.load_linear_gpu(&qn, None, LinearFormat::Q8_0)?,
                src.load_linear_gpu(&kn, None, LinearFormat::Q8_0)?,
            )
        } else if src.has_tensor(&qkn) {
            let sh = src.tensor_shape(&qkn)?;
            let n_in = sh[1];
            let q_rows = cfg.indexer_n_head * cfg.indexer_head_size;
            let k_rows = cfg.indexer_head_size;
            if sh.len() != 2 || sh[0] < q_rows + k_rows || (n_in & 31) != 0 {
                return Ok(None);
            }
            let vals = src.load_f32(&qkn)?;
            let q_vals = &vals[..q_rows * n_in];
            let k_vals = &vals[q_rows * n_in..(q_rows + k_rows) * n_in];
            let q_q8 = crate::weights::dequant::quantize_f32_rows_to_q(q_vals, false);
            let k_q8 = crate::weights::dequant::quantize_f32_rows_to_q(k_vals, false);
            (
                GpuLinear { w: crate::weights::upload_bytes(&q_q8)?, bias: None, fmt: LinearFormat::Q8_0, n_out: q_rows, n_in, lora: Vec::new() },
                GpuLinear { w: crate::weights::upload_bytes(&k_q8)?, bias: None, fmt: LinearFormat::Q8_0, n_out: k_rows, n_in, lora: Vec::new() },
            )
        } else {
            return Ok(None);
        };
        let q_norm = src.load_f32_dev(&qnw)?;
        let k_norm = src.load_f32_dev(&knw)?;
        Ok(Some(Self { wq, wk, q_norm, k_norm }))
    }
}

impl QsaState {
    pub fn pool_capacity(max_ctx: usize, kpool: usize) -> usize {
        (max_ctx + kpool - 1) / kpool + 16
    }

    pub fn pool_bytes(pool_cap: usize, idx_dim: usize) -> usize {
        pool_cap * (idx_dim + 4)
    }

    pub fn raw_ring_bytes(idx_dim: usize) -> usize {
        QSA_RAW_RING * idx_dim * 2
    }

    pub fn try_new(
        src: &WeightSource,
        cfg: &LlmConfig,
        is_gguf: bool,
        lp: &str,
        layer_offset: usize,
        n_layers: usize,
        kv_layer_map: &[usize],
        n_kv_layers: usize,
        max_ctx: usize,
        max_batch: usize,
    ) -> Result<Option<Self>> {
        if std::env::var("RAD_NO_QSA").ok().as_deref() == Some("1") {
            return Ok(None);
        }
        let n_idx_h = cfg.indexer_n_head;
        let idx_dim = cfg.indexer_head_size;
        let kpool = cfg.indexer_kpool;
        let top_k = cfg.indexer_top_k;
        if n_idx_h != 4 || idx_dim != 128 || kpool < 2 || top_k < kpool || (top_k % kpool) != 0 {
            return Ok(None);
        }
        let top_k_blocks = top_k / kpool;
        let mut layers = Vec::with_capacity(n_layers);
        let mut any = false;
        for local_i in 0..n_layers {
            let gi = layer_offset + local_i;
            let w = if is_gguf {
                QsaLayerWeights::try_load_gguf(src, &format!("blk.{gi}"), cfg)?
            } else {
                QsaLayerWeights::try_load_hf(src, &format!("{lp}{gi}"), cfg)?
            };
            if w.is_some() {
                any = true;
            }
            layers.push(w);
        }
        if !any {
            return Ok(None);
        }
        let pool_cap = Self::pool_capacity(max_ctx, kpool);
        let raw_b = Self::raw_ring_bytes(idx_dim);
        let pool_b = Self::pool_bytes(pool_cap, idx_dim);
        let mut kv: Vec<Option<QsaKvLayer>> = (0..n_kv_layers).map(|_| None).collect();
        for local_i in 0..n_layers {
            if layers[local_i].is_some() {
                let kv_idx = kv_layer_map[local_i];
                if kv_idx < kv.len() && kv[kv_idx].is_none() {
                    kv[kv_idx] = Some(QsaKvLayer {
                        k_raw: dev_alloc(raw_b)?,
                        k_pool: dev_alloc(pool_b)?,
                        max_ctx,
                    });
                }
            }
        }
        let q_f32 = dev_alloc(max_batch * n_idx_h * idx_dim * 4)?;
        let k_f32 = dev_alloc(max_batch * idx_dim * 4)?;
        let q_f16 = dev_alloc(max_batch * n_idx_h * (idx_dim + 4))?;
        let top_blocks = dev_alloc(max_batch * top_k_blocks * 4)?;
        let n_sel = dev_alloc(max_batch * 4)?;
        Ok(Some(Self {
            n_idx_h,
            idx_dim,
            kpool,
            top_k_blocks,
            max_ctx,
            pool_cap,
            layers,
            kv,
            q_f32,
            k_f32,
            q_f16,
            top_blocks,
            n_sel,
        }))
    }

    pub fn try_new_single(
        src: &WeightSource,
        cfg: &LlmConfig,
        is_gguf: bool,
        prefix: &str,
        max_ctx: usize,
        max_batch: usize,
    ) -> Result<Option<Self>> {
        if std::env::var("RAD_NO_QSA").ok().as_deref() == Some("1") {
            return Ok(None);
        }
        let n_idx_h = cfg.indexer_n_head;
        let idx_dim = cfg.indexer_head_size;
        let kpool = cfg.indexer_kpool;
        let top_k = cfg.indexer_top_k;
        if n_idx_h != 4 || idx_dim != 128 || kpool < 2 || top_k < kpool || (top_k % kpool) != 0 {
            return Ok(None);
        }
        let w = if is_gguf {
            QsaLayerWeights::try_load_gguf(src, prefix, cfg)?
        } else {
            QsaLayerWeights::try_load_hf(src, prefix, cfg)?
        };
        let Some(w) = w else { return Ok(None) };
        let top_k_blocks = top_k / kpool;
        let pool_cap = Self::pool_capacity(max_ctx, kpool);
        let kvl = QsaKvLayer {
            k_raw: dev_alloc(Self::raw_ring_bytes(idx_dim))?,
            k_pool: dev_alloc(Self::pool_bytes(pool_cap, idx_dim))?,
            max_ctx,
        };
        Ok(Some(Self {
            n_idx_h,
            idx_dim,
            kpool,
            top_k_blocks,
            max_ctx,
            pool_cap,
            layers: vec![Some(w)],
            kv: vec![Some(kvl)],
            q_f32: dev_alloc(max_batch * n_idx_h * idx_dim * 4)?,
            k_f32: dev_alloc(max_batch * idx_dim * 4)?,
            q_f16: dev_alloc(max_batch * n_idx_h * (idx_dim + 4))?,
            top_blocks: dev_alloc(max_batch * top_k_blocks * 4)?,
            n_sel: dev_alloc(max_batch * 4)?,
        }))
    }

    pub fn alloc_kv_slot(&self) -> Result<Vec<Option<QsaKvLayer>>> {
        self.alloc_kv_slot_ctx(self.max_ctx)
    }

    pub fn alloc_kv_slot_ctx(&self, slot_ctx: usize) -> Result<Vec<Option<QsaKvLayer>>> {
        let eff_ctx = slot_ctx.min(self.max_ctx).max(self.kpool);
        let pcap = Self::pool_capacity(eff_ctx, self.kpool);
        let raw_b = Self::raw_ring_bytes(self.idx_dim);
        let pool_b = Self::pool_bytes(pcap, self.idx_dim);
        let mut out = Vec::with_capacity(self.kv.len());
        for opt in &self.kv {
            if opt.is_some() {
                out.push(Some(QsaKvLayer {
                    k_raw: dev_alloc(raw_b)?,
                    k_pool: dev_alloc(pool_b)?,
                    max_ctx: eff_ctx,
                }));
            } else {
                out.push(None);
            }
        }
        Ok(out)
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes_ctx(self.max_ctx)
    }

    pub fn slot_bytes_ctx(&self, slot_ctx: usize) -> usize {
        let eff_ctx = slot_ctx.min(self.max_ctx).max(self.kpool);
        let pcap = Self::pool_capacity(eff_ctx, self.kpool);
        let per = Self::raw_ring_bytes(self.idx_dim) + Self::pool_bytes(pcap, self.idx_dim);
        let n_active = self.kv.iter().filter(|o| o.is_some()).count();
        n_active * per
    }

    pub fn run_prep_k_only(
        &self,
        s: HipStream,
        li: usize,
        kv_idx: usize,
        xq_ptr: *const core::ffi::c_void,
        x_f32_ptr: *const f32,
        d_pos: *const i32,
        d_kv_pos: *const i32,
        b: usize,
        rope_dim: i32,
        rope_theta: f32,
        eps: f32,
        neox: i32,
        norm_offset: f32,
    ) -> Result<()> {
        let Some(lw) = self.layers.get(li).and_then(|o| o.as_ref()) else { return Ok(()) };
        let Some(kvl) = self.kv.get(kv_idx).and_then(|o| o.as_ref()) else { return Ok(()) };
        lw.wk.matmul_prequant(s, xq_ptr, x_f32_ptr, self.k_f32.ptr as *mut f32, b)?;
        unsafe {
            ops_ext::rad_llm_qsa_prep(
                s,
                self.q_f32.ptr as *const f32,
                self.k_f32.ptr as *const f32,
                lw.q_norm.ptr as *const f32,
                lw.k_norm.ptr as *const f32,
                kvl.k_raw.ptr as *mut u16,
                kvl.k_pool.ptr as *mut u16,
                self.q_f16.ptr as *mut u16,
                d_pos,
                d_kv_pos,
                b as i32,
                self.n_idx_h as i32,
                self.idx_dim as i32,
                self.kpool as i32,
                rope_dim,
                kvl.max_ctx as i32,
                rope_theta,
                eps,
                neox,
                norm_offset,
            );
        }
        Ok(())
    }

    pub fn has_layer(&self, li: usize, kv_idx: usize) -> bool {
        self.layers.get(li).and_then(|o| o.as_ref()).is_some()
            && self.kv.get(kv_idx).and_then(|o| o.as_ref()).is_some()
    }

    pub fn run_prep_and_select(
        &self,
        s: HipStream,
        li: usize,
        kv_idx: usize,
        xq_ptr: *const core::ffi::c_void,
        x_f32_ptr: *const f32,
        d_pos: *const i32,
        d_kv_pos: *const i32,
        d_pos0_opt: *const i32,
        pos0_imm: i32,
        b: usize,
        rope_dim: i32,
        rope_theta: f32,
        eps: f32,
        neox: i32,
        norm_offset: f32,
        is_tree: bool,
    ) -> Result<bool> {
        let lw = match self.layers.get(li).and_then(|o| o.as_ref()) {
            Some(w) => w,
            None => return Ok(false),
        };
        let kvl = match self.kv.get(kv_idx).and_then(|o| o.as_ref()) {
            Some(k) => k,
            None => return Ok(false),
        };
        let mut qk_pair_done = false;
        if b >= 1 && b <= 16 && lw.wq.fmt == LinearFormat::Q8_0 && lw.wk.fmt == LinearFormat::Q8_0 && lw.wq.bias.is_none() && lw.wk.bias.is_none() {
            qk_pair_done = unsafe {
                ops_ext::rad_llm_pair_q4_b14(
                    s,
                    lw.wq.w.ptr as *const u8,
                    lw.wk.w.ptr as *const u8,
                    xq_ptr,
                    self.q_f32.ptr as *mut f32,
                    self.k_f32.ptr as *mut f32,
                    lw.wq.n_out as i32,
                    lw.wk.n_out as i32,
                    -(lw.wq.n_in as i32),
                    b as i32,
                ) == 0
            };
        }
        if !qk_pair_done {
            lw.wq.matmul_prequant(s, xq_ptr, x_f32_ptr, self.q_f32.ptr as *mut f32, b)?;
            lw.wk.matmul_prequant(s, xq_ptr, x_f32_ptr, self.k_f32.ptr as *mut f32, b)?;
        }
        let rc1 = unsafe {
            ops_ext::rad_llm_qsa_prep(
                s,
                self.q_f32.ptr as *const f32,
                self.k_f32.ptr as *const f32,
                lw.q_norm.ptr as *const f32,
                lw.k_norm.ptr as *const f32,
                kvl.k_raw.ptr as *mut u16,
                kvl.k_pool.ptr as *mut u16,
                self.q_f16.ptr as *mut u16,
                d_pos,
                d_kv_pos,
                b as i32,
                self.n_idx_h as i32,
                self.idx_dim as i32,
                self.kpool as i32,
                rope_dim,
                kvl.max_ctx as i32,
                rope_theta,
                eps,
                neox,
                norm_offset,
            )
        };
        if rc1 != 0 {
            return Ok(false);
        }
        let rc2 = unsafe {
            ops_ext::rad_llm_qsa_select_top(
                s,
                self.q_f16.ptr as *const u16,
                kvl.k_pool.ptr as *const u16,
                d_pos0_opt,
                pos0_imm,
                b as i32,
                self.n_idx_h as i32,
                self.idx_dim as i32,
                self.kpool as i32,
                self.top_k_blocks as i32,
                kvl.max_ctx as i32,
                if is_tree { 1 } else { 0 },
                self.top_blocks.ptr as *mut i32,
                self.n_sel.ptr as *mut i32,
            )
        };
        Ok(rc2 == 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_verify_step(
        &self,
        s: HipStream,
        li: usize,
        kv_idx: usize,
        xq_ptr: *const core::ffi::c_void,
        x_f32_ptr: *const f32,
        d_pos: *const i32,
        d_kv_pos: *const i32,
        d_pos0_opt: *const i32,
        pos0_imm: i32,
        b: usize,
        rope_dim: i32,
        rope_theta: f32,
        eps: f32,
        neox: i32,
        norm_offset: f32,
        short_qsa: bool,
    ) -> Result<bool> {
        if short_qsa {
            self.run_prep_k_only(s, li, kv_idx, xq_ptr, x_f32_ptr, d_pos, d_kv_pos, b, rope_dim, rope_theta, eps, neox, norm_offset)?;
            return Ok(false);
        }
        self.run_prep_and_select(s, li, kv_idx, xq_ptr, x_f32_ptr, d_pos, d_kv_pos, d_pos0_opt, pos0_imm, b, rope_dim, rope_theta, eps, neox, norm_offset, true)
    }

    pub fn run_multi_proj(
        &self,
        s: HipStream,
        li: usize,
        xq_ptr: *const core::ffi::c_void,
        x_f32_ptr: *const f32,
        b: usize,
        need_q: bool,
    ) -> Result<bool> {
        let Some(lw) = self.layers.get(li).and_then(|o| o.as_ref()) else { return Ok(false) };
        if need_q {
            lw.wq.matmul_prequant(s, xq_ptr, x_f32_ptr, self.q_f32.ptr as *mut f32, b)?;
        }
        lw.wk.matmul_prequant(s, xq_ptr, x_f32_ptr, self.k_f32.ptr as *mut f32, b)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_multi_prep_k_dev_raw(
        &self,
        s: HipStream,
        li: usize,
        kr_ptrs: *const *mut u16,
        kp_ptrs: *const *mut u16,
        offs: *const i32,
        lens: *const i32,
        d_pos: *const i32,
        d_kv_pos: *const i32,
        n_users_arg: i32,
        rope_dim: i32,
        rope_theta: f32,
        eps: f32,
        neox: i32,
        norm_offset: f32,
    ) -> bool {
        let Some(lw) = self.layers.get(li).and_then(|o| o.as_ref()) else { return false };
        unsafe {
            ops_ext::rad_llm_qsa_prep_k_multi(
                s,
                self.k_f32.ptr as *const f32,
                lw.k_norm.ptr as *const f32,
                kr_ptrs,
                kp_ptrs,
                offs,
                lens,
                d_pos,
                d_kv_pos,
                n_users_arg,
                self.idx_dim as i32,
                self.kpool as i32,
                rope_dim,
                self.max_ctx as i32,
                rope_theta,
                eps,
                neox,
                norm_offset,
            ) == 0
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_multi_prep_k_dev(
        &self,
        s: HipStream,
        li: usize,
        kr_ptrs: *const *mut u16,
        kp_ptrs: *const *mut u16,
        offs: &[i32],
        lens: &[i32],
        d_pos: *const i32,
        d_kv_pos: *const i32,
        n_users_arg: i32,
        rope_dim: i32,
        rope_theta: f32,
        eps: f32,
        neox: i32,
        norm_offset: f32,
    ) -> bool {
        self.run_multi_prep_k_dev_raw(s, li, kr_ptrs, kp_ptrs, offs.as_ptr(), lens.as_ptr(), d_pos, d_kv_pos, n_users_arg, rope_dim, rope_theta, eps, neox, norm_offset)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_multi_prep_k_dev_caps_raw(
        &self,
        s: HipStream,
        li: usize,
        kr_ptrs: *const *mut u16,
        kp_ptrs: *const *mut u16,
        offs: *const i32,
        lens: *const i32,
        caps: *const u64,
        d_pos: *const i32,
        d_kv_pos: *const i32,
        n_users_arg: i32,
        rope_dim: i32,
        rope_theta: f32,
        eps: f32,
        neox: i32,
        norm_offset: f32,
    ) -> bool {
        let Some(lw) = self.layers.get(li).and_then(|o| o.as_ref()) else { return false };
        unsafe {
            ops_ext::rad_llm_qsa_prep_k_multi_caps(
                s,
                self.k_f32.ptr as *const f32,
                lw.k_norm.ptr as *const f32,
                kr_ptrs,
                kp_ptrs,
                offs,
                lens,
                caps,
                d_pos,
                d_kv_pos,
                n_users_arg,
                self.idx_dim as i32,
                self.kpool as i32,
                rope_dim,
                rope_theta,
                eps,
                neox,
                norm_offset,
            ) == 0
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_multi_prep_k_dev_caps(
        &self,
        s: HipStream,
        li: usize,
        kr_ptrs: *const *mut u16,
        kp_ptrs: *const *mut u16,
        offs: &[i32],
        lens: &[i32],
        caps: *const u64,
        d_pos: *const i32,
        d_kv_pos: *const i32,
        n_users_arg: i32,
        rope_dim: i32,
        rope_theta: f32,
        eps: f32,
        neox: i32,
        norm_offset: f32,
    ) -> bool {
        self.run_multi_prep_k_dev_caps_raw(s, li, kr_ptrs, kp_ptrs, offs.as_ptr(), lens.as_ptr(), caps, d_pos, d_kv_pos, n_users_arg, rope_dim, rope_theta, eps, neox, norm_offset)
    }

    pub fn run_multi_slot_prep_only(
        &self,
        s: HipStream,
        li: usize,
        k_raw: *mut u16,
        k_pool: *mut u16,
        slot_max_ctx: usize,
        slot_j: usize,
        d_pos: *const i32,
        d_kv_pos: *const i32,
        rope_dim: i32,
        rope_theta: f32,
        eps: f32,
        neox: i32,
        norm_offset: f32,
    ) -> bool {
        let Some(lw) = self.layers.get(li).and_then(|o| o.as_ref()) else { return false };
        let q_ptr = unsafe { (self.q_f32.ptr as *const f32).add(slot_j * self.n_idx_h * self.idx_dim) };
        let k_ptr = unsafe { (self.k_f32.ptr as *const f32).add(slot_j * self.idx_dim) };
        let rc = unsafe {
            ops_ext::rad_llm_qsa_prep(
                s,
                q_ptr,
                k_ptr,
                lw.q_norm.ptr as *const f32,
                lw.k_norm.ptr as *const f32,
                k_raw,
                k_pool,
                self.q_f16.ptr as *mut u16,
                d_pos.add(slot_j),
                d_kv_pos.add(slot_j),
                1,
                self.n_idx_h as i32,
                self.idx_dim as i32,
                self.kpool as i32,
                rope_dim,
                slot_max_ctx as i32,
                rope_theta,
                eps,
                neox,
                norm_offset,
            )
        };
        rc == 0
    }

    pub fn run_multi_slot_select(
        &self,
        s: HipStream,
        li: usize,
        k_raw: *mut u16,
        k_pool: *mut u16,
        slot_max_ctx: usize,
        slot_j: usize,
        d_pos: *const i32,
        d_kv_pos: *const i32,
        rope_dim: i32,
        rope_theta: f32,
        eps: f32,
        neox: i32,
        norm_offset: f32,
    ) -> bool {
        if !self.run_multi_slot_prep_only(s, li, k_raw, k_pool, slot_max_ctx, slot_j, d_pos, d_kv_pos, rope_dim, rope_theta, eps, neox, norm_offset) {
            return false;
        }
        let rc2 = unsafe {
            ops_ext::rad_llm_qsa_select_top(
                s,
                self.q_f16.ptr as *const u16,
                k_pool as *const u16,
                d_kv_pos.add(slot_j),
                0,
                1,
                self.n_idx_h as i32,
                self.idx_dim as i32,
                self.kpool as i32,
                self.top_k_blocks as i32,
                slot_max_ctx as i32,
                0,
                self.top_blocks.ptr as *mut i32,
                self.n_sel.ptr as *mut i32,
            )
        };
        rc2 == 0
    }

    pub fn run_multi_slot_select_slice(
        &self,
        s: HipStream,
        li: usize,
        k_raw: *mut u16,
        k_pool: *mut u16,
        slot_max_ctx: usize,
        off: usize,
        len: usize,
        d_pos: *const i32,
        d_kv_pos: *const i32,
        d_pos0_opt: *const i32,
        pos0_imm: i32,
        rope_dim: i32,
        rope_theta: f32,
        eps: f32,
        neox: i32,
        norm_offset: f32,
        need_select: bool,
    ) -> bool {
        let Some(lw) = self.layers.get(li).and_then(|o| o.as_ref()) else { return false };
        let q_ptr = unsafe { (self.q_f32.ptr as *const f32).add(off * self.n_idx_h * self.idx_dim) };
        let k_ptr = unsafe { (self.k_f32.ptr as *const f32).add(off * self.idx_dim) };
        let rc1 = unsafe {
            ops_ext::rad_llm_qsa_prep(
                s,
                q_ptr,
                k_ptr,
                lw.q_norm.ptr as *const f32,
                lw.k_norm.ptr as *const f32,
                k_raw,
                k_pool,
                self.q_f16.ptr as *mut u16,
                d_pos.add(off),
                d_kv_pos.add(off),
                len as i32,
                self.n_idx_h as i32,
                self.idx_dim as i32,
                self.kpool as i32,
                rope_dim,
                slot_max_ctx as i32,
                rope_theta,
                eps,
                neox,
                norm_offset,
            )
        };
        if rc1 != 0 {
            return false;
        }
        if !need_select {
            return true;
        }
        let rc2 = unsafe {
            ops_ext::rad_llm_qsa_select_top(
                s,
                self.q_f16.ptr as *const u16,
                k_pool as *const u16,
                d_pos0_opt,
                pos0_imm,
                len as i32,
                self.n_idx_h as i32,
                self.idx_dim as i32,
                self.kpool as i32,
                self.top_k_blocks as i32,
                slot_max_ctx as i32,
                1,
                self.top_blocks.ptr as *mut i32,
                self.n_sel.ptr as *mut i32,
            )
        };
        rc2 == 0
    }

    pub fn run_sparse_f16(
        &self,
        s: HipStream,
        q: *const f32,
        kc: *const u16,
        vc: *const u16,
        d_tree_anc: *const u64,
        out: *mut f32,
        d_pos0_opt: *const i32,
        pos0_imm: i32,
        b: usize,
        n_head: i32,
        n_head_kv: i32,
        dh: i32,
        softcap: f32,
        is_tree: bool,
    ) -> bool {
        self.run_sparse_f16_ctx(s, q, kc, vc, d_tree_anc, out, d_pos0_opt, pos0_imm, b, n_head, n_head_kv, dh, self.max_ctx, softcap, is_tree)
    }

    pub fn run_sparse_f16_ctx(
        &self,
        s: HipStream,
        q: *const f32,
        kc: *const u16,
        vc: *const u16,
        d_tree_anc: *const u64,
        out: *mut f32,
        d_pos0_opt: *const i32,
        pos0_imm: i32,
        b: usize,
        n_head: i32,
        n_head_kv: i32,
        dh: i32,
        kv_max_ctx: usize,
        softcap: f32,
        is_tree: bool,
    ) -> bool {
        let rc = unsafe {
            ops_ext::rad_llm_gqa_qsa_f16(
                s,
                q,
                kc,
                vc,
                d_tree_anc,
                self.top_blocks.ptr as *const i32,
                self.n_sel.ptr as *const i32,
                out,
                d_pos0_opt,
                pos0_imm,
                b as i32,
                n_head,
                n_head_kv,
                dh,
                kv_max_ctx as i32,
                self.kpool as i32,
                self.top_k_blocks as i32,
                softcap,
                if is_tree { 1 } else { 0 },
            )
        };
        rc == 0
    }

    pub fn run_sparse_tq(
        &self,
        s: HipStream,
        q: *const f32,
        k_tq: *const u32,
        v_tq: *const u32,
        d_tree_anc: *const u64,
        out: *mut f32,
        d_pos0_opt: *const i32,
        pos0_imm: i32,
        b: usize,
        n_head: i32,
        n_head_kv: i32,
        dh: i32,
        softcap: f32,
        bits: i32,
        is_tree: bool,
    ) -> bool {
        let rc = unsafe {
            ops_ext::rad_llm_gqa_qsa_tq(
                s,
                q,
                k_tq,
                v_tq,
                d_tree_anc,
                self.top_blocks.ptr as *const i32,
                self.n_sel.ptr as *const i32,
                out,
                d_pos0_opt,
                pos0_imm,
                b as i32,
                n_head,
                n_head_kv,
                dh,
                self.kpool as i32,
                self.top_k_blocks as i32,
                softcap,
                bits,
                if is_tree { 1 } else { 0 },
            )
        };
        rc == 0
    }
}
