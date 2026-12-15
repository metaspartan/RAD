use anyhow::{anyhow, Result};
use rad_hip::{DevBuf, HipStream};
use crate::arch::config::LlmConfig;
use crate::arch::ops_ext;
use crate::weights::dequant;
use crate::weights::ssd_stream::SsdPleReader;
use crate::weights::{dev_alloc, dev_copy_from, GpuLinear, LinearFormat, WeightSource};

pub struct Dsv41Attn {
    pub wq_a: GpuLinear,
    pub q_a_norm: DevBuf,
    pub wq_b: GpuLinear,
    pub wkv: GpuLinear,
    pub kv_norm: DevBuf,
    pub sinks: Option<DevBuf>,
    pub wo_a_groups: Vec<GpuLinear>,
    pub wo_b: GpuLinear,
    pub local_kv_ring: DevBuf,
    pub raw_ring: usize,
    pub compress_ratio: usize,
    pub comp_slot_idx: Option<usize>,
    pub o_groups: usize,
    pub o_lora_rank: usize,
    pub group_in_dim: usize,
}

pub struct Dsv41CompSlot {
    pub layer_id: usize,
    pub ratio: usize,
    pub wkv: GpuLinear,
    pub wgate: Option<GpuLinear>,
    pub norm: DevBuf,
    pub raw_kv: Option<DevBuf>,
    pub raw_gate: Option<DevBuf>,
    pub comp_kv: DevBuf,
    pub raw_ring: usize,
}

pub struct Dsv41MhcLayer {
    pub attn_fn: GpuLinear,
    pub attn_base: DevBuf,
    pub attn_scale: DevBuf,
    pub ffn_fn: GpuLinear,
    pub ffn_base: DevBuf,
    pub ffn_scale: DevBuf,
}

pub struct Dsv41MhcState {
    pub layers: Vec<Dsv41MhcLayer>,
    pub comp_slots: Vec<Dsv41CompSlot>,
    pub streams: DevBuf,
    pub h_coeff: DevBuf,
    pub pre_a: DevBuf,
    pub pre_b: DevBuf,
    pub q_lora_buf: DevBuf,
    pub wo_mid_buf: DevBuf,
    pub comp_kv_tmp: DevBuf,
    pub comp_gate_tmp: DevBuf,
    pub d: usize,
    pub sinkhorn_iters: usize,
    pub hc_eps: f32,
}

pub struct Dsv41EngramLayer {
    pub layer_id: usize,
    pub table_idx: usize,
    pub gate_w: DevBuf,
    pub wkv: GpuLinear,
}

pub struct Dsv41EngramState {
    pub reader: SsdPleReader,
    pub head_dim: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub n_heads_per_layer: usize,
    pub token_map: Vec<i64>,
    pub pad_comp: i64,
    pub multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
    pub layers: Vec<Dsv41EngramLayer>,
    pub tok_history: Vec<i32>,
    pub host_in: Vec<f32>,
    pub d_in: DevBuf,
    pub d_kv: DevBuf,
    pub d: usize,
}

pub fn has_dsv41_attn_tensors(src: &WeightSource, li: usize) -> bool {
    let p = format!("blk.{li}");
    src.has_tensor(&format!("{p}.attn_q_a.weight"))
        && src.has_tensor(&format!("{p}.attn_kv.weight"))
        && src.has_tensor(&format!("{p}.attn_output_a.weight"))
        && src.has_tensor(&format!("{p}.attn_output_b.weight"))
}

pub fn load_dsv41_comp_slots(
    src: &WeightSource,
    cfg: &LlmConfig,
    max_ctx: usize,
    max_batch: usize,
    lin_fmt: LinearFormat,
) -> Result<Vec<Dsv41CompSlot>> {
    let raw_ring = (cfg.swa_window + max_batch + 16).next_power_of_two().max(512);
    let mut slots = Vec::new();
    for &lid in &cfg.kv_source_layers {
        if lid >= cfg.n_layer {
            continue;
        }
        let p = format!("blk.{lid}");
        if !src.has_tensor(&format!("{p}.attn_compressor_kv.weight")) {
            continue;
        }
        let ratio = cfg.compress_ratios.get(lid).copied().unwrap_or(1).max(1);
        let wkv = src.load_linear_gpu(&format!("{p}.attn_compressor_kv.weight"), None, lin_fmt)?;
        let wgate = if ratio > 1 && src.has_tensor(&format!("{p}.attn_compressor_gate.weight")) {
            Some(src.load_linear_gpu(&format!("{p}.attn_compressor_gate.weight"), None, lin_fmt)?)
        } else {
            None
        };
        let norm = src.load_f32_dev(&format!("{p}.attn_compressor_norm.weight"))?;
        let raw_kv = if ratio > 1 {
            Some(dev_alloc(raw_ring * cfg.head_dim * 2)?)
        } else {
            None
        };
        let raw_gate = if ratio > 1 {
            Some(dev_alloc(raw_ring * cfg.head_dim * 2)?)
        } else {
            None
        };
        let comp_cap = (max_ctx / ratio).max(1);
        let comp_kv = dev_alloc(comp_cap * cfg.head_dim * 2)?;
        slots.push(Dsv41CompSlot {
            layer_id: lid,
            ratio,
            wkv,
            wgate,
            norm,
            raw_kv,
            raw_gate,
            comp_kv,
            raw_ring,
        });
    }
    Ok(slots)
}

pub fn load_dsv41_attn(
    src: &WeightSource,
    cfg: &LlmConfig,
    li: usize,
    max_batch: usize,
    lin_fmt: LinearFormat,
    comp_slots: &[Dsv41CompSlot],
) -> Result<Dsv41Attn> {
    let p = format!("blk.{li}");
    let wq_a = src.load_linear_gpu(&format!("{p}.attn_q_a.weight"), None, lin_fmt)?;
    let q_a_norm = src.load_f32_dev(&format!("{p}.attn_q_a_norm.weight"))?;
    let wq_b = src.load_linear_gpu(&format!("{p}.attn_q_b.weight"), None, lin_fmt)?;
    let wkv = src.load_linear_gpu(&format!("{p}.attn_kv.weight"), None, lin_fmt)?;
    let kv_norm = src.load_f32_dev(&format!("{p}.attn_kv_a_norm.weight"))?;
    let sinks = if src.has_tensor(&format!("{p}.attn_sinks.weight")) {
        Some(src.load_f32_dev(&format!("{p}.attn_sinks.weight"))?)
    } else {
        None
    };
    let o_groups = cfg.o_groups.max(1);
    let o_lora_rank = if cfg.o_lora_rank > 0 {
        cfg.o_lora_rank
    } else {
        src.tensor_shape(&format!("{p}.attn_output_a.weight"))?[0] / o_groups
    };
    let mut wo_a_groups = Vec::with_capacity(o_groups);
    let woa_name = format!("{p}.attn_output_a.weight");
    for g in 0..o_groups {
        wo_a_groups.push(src.load_linear_gpu_row_range(&woa_name, g * o_lora_rank, o_lora_rank, lin_fmt)?);
    }
    let group_in_dim = wo_a_groups[0].n_in;
    let wo_b = src.load_linear_gpu(&format!("{p}.attn_output_b.weight"), None, lin_fmt)?;
    let raw_ring = (cfg.swa_window + max_batch + 16).next_power_of_two().max(512);
    let local_kv_ring = dev_alloc(raw_ring * cfg.head_dim * 2)?;
    let compress_ratio = cfg.compress_ratios.get(li).copied().unwrap_or(0);
    let comp_slot_idx = if compress_ratio > 0 {
        comp_slots.iter().rposition(|cs| cs.layer_id <= li)
    } else {
        None
    };
    Ok(Dsv41Attn {
        wq_a,
        q_a_norm,
        wq_b,
        wkv,
        kv_norm,
        sinks,
        wo_a_groups,
        wo_b,
        local_kv_ring,
        raw_ring,
        compress_ratio,
        comp_slot_idx,
        o_groups,
        o_lora_rank,
        group_in_dim,
    })
}

impl Dsv41MhcState {
    pub fn try_load(
        src: &WeightSource,
        cfg: &LlmConfig,
        comp_slots: Vec<Dsv41CompSlot>,
        max_batch: usize,
    ) -> Result<Option<Self>> {
        if !src.has_tensor("blk.0.hc_attn_fn.weight") {
            return Ok(None);
        }
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let p = format!("blk.{i}");
            layers.push(Dsv41MhcLayer {
                attn_fn: src.load_linear_gpu(&format!("{p}.hc_attn_fn.weight"), None, LinearFormat::F32)?,
                attn_base: src.load_f32_dev(&format!("{p}.hc_attn_base.weight"))?,
                attn_scale: src.load_f32_dev(&format!("{p}.hc_attn_scale.weight"))?,
                ffn_fn: src.load_linear_gpu(&format!("{p}.hc_ffn_fn.weight"), None, LinearFormat::F32)?,
                ffn_base: src.load_f32_dev(&format!("{p}.hc_ffn_base.weight"))?,
                ffn_scale: src.load_f32_dev(&format!("{p}.hc_ffn_scale.weight"))?,
            });
        }
        let d = cfg.n_embd;
        let q_lora_rank = cfg.q_lora_rank.max(1);
        let o_mid = (cfg.o_groups.max(1) * cfg.o_lora_rank.max(1)).max(d);
        Ok(Some(Self {
            layers,
            comp_slots,
            streams: dev_alloc(max_batch * 4 * d * 4)?,
            h_coeff: dev_alloc(max_batch * 24 * 4)?,
            pre_a: dev_alloc(max_batch * 4 * 4)?,
            pre_b: dev_alloc(max_batch * 4 * 4)?,
            q_lora_buf: dev_alloc(max_batch * q_lora_rank * 4)?,
            wo_mid_buf: dev_alloc(max_batch * o_mid * 4)?,
            comp_kv_tmp: dev_alloc(max_batch * cfg.head_dim * 4)?,
            comp_gate_tmp: dev_alloc(max_batch * cfg.head_dim * 4)?,
            d,
            sinkhorn_iters: cfg.hc_sinkhorn_iters.max(1),
            hc_eps: cfg.hc_eps,
        }))
    }

    pub fn init_from_embd(&self, s: HipStream, cur: &DevBuf, b: usize) -> Result<()> {
        unsafe {
            ops_ext::rad_llm_dsv41_mhc_sinkhorn_mix(
                s,
                self.streams.ptr as *mut f32,
                cur.ptr as *mut f32,
                std::ptr::null(),
                self.d as i32,
                b as i32,
                -1,
                self.hc_eps,
            );
        }
        Ok(())
    }

    pub fn pre_attn(
        &self,
        s: HipStream,
        li: usize,
        norm_w: &DevBuf,
        norm_out: &DevBuf,
        xq_scratch: *mut core::ffi::c_void,
        b: usize,
        rms_eps: f32,
    ) -> Result<()> {
        let ml = &self.layers[li];
        ml.attn_fn.matmul(s, self.streams.ptr as *const f32, xq_scratch, self.h_coeff.ptr as *mut f32, b)?;
        let prev = if li == 0 { std::ptr::null() } else { self.pre_b.ptr as *const f32 };
        unsafe {
            ops_ext::rad_llm_dsv41_mhc_pre_mix(
                s,
                self.streams.ptr as *const f32,
                self.h_coeff.ptr as *mut f32,
                ml.attn_base.ptr as *const f32,
                ml.attn_scale.ptr as *const f32,
                prev,
                norm_w.ptr as *const f32,
                self.pre_a.ptr as *mut f32,
                norm_out.ptr as *mut f32,
                self.d as i32,
                b as i32,
                rms_eps,
                self.hc_eps,
            );
        }
        Ok(())
    }

    pub fn post_attn_pre_ffn(
        &self,
        s: HipStream,
        li: usize,
        branch_out: &DevBuf,
        ffn_norm_w: &DevBuf,
        norm_out: &DevBuf,
        xq_scratch: *mut core::ffi::c_void,
        b: usize,
        rms_eps: f32,
    ) -> Result<()> {
        let ml = &self.layers[li];
        unsafe {
            ops_ext::rad_llm_dsv41_mhc_sinkhorn_mix(
                s,
                self.streams.ptr as *mut f32,
                branch_out.ptr as *mut f32,
                self.h_coeff.ptr as *const f32,
                self.d as i32,
                b as i32,
                self.sinkhorn_iters as i32,
                self.hc_eps,
            );
        }
        ml.ffn_fn.matmul(s, self.streams.ptr as *const f32, xq_scratch, self.h_coeff.ptr as *mut f32, b)?;
        unsafe {
            ops_ext::rad_llm_dsv41_mhc_pre_mix(
                s,
                self.streams.ptr as *const f32,
                self.h_coeff.ptr as *mut f32,
                ml.ffn_base.ptr as *const f32,
                ml.ffn_scale.ptr as *const f32,
                self.pre_a.ptr as *const f32,
                ffn_norm_w.ptr as *const f32,
                self.pre_b.ptr as *mut f32,
                norm_out.ptr as *mut f32,
                self.d as i32,
                b as i32,
                rms_eps,
                self.hc_eps,
            );
        }
        Ok(())
    }

    pub fn post_ffn(&self, s: HipStream, branch_out: &DevBuf, b: usize) -> Result<()> {
        unsafe {
            ops_ext::rad_llm_dsv41_mhc_sinkhorn_mix(
                s,
                self.streams.ptr as *mut f32,
                branch_out.ptr as *mut f32,
                self.h_coeff.ptr as *const f32,
                self.d as i32,
                b as i32,
                self.sinkhorn_iters as i32,
                self.hc_eps,
            );
        }
        Ok(())
    }

    pub fn collapse_mean(&self, s: HipStream, out: &DevBuf, b: usize) -> Result<()> {
        unsafe {
            ops_ext::rad_llm_dsv41_mhc_sinkhorn_mix(
                s,
                self.streams.ptr as *mut f32,
                out.ptr as *mut f32,
                std::ptr::null(),
                self.d as i32,
                b as i32,
                0,
                self.hc_eps,
            );
        }
        Ok(())
    }
}

pub fn run_dsv41_attn(
    s: HipStream,
    cfg: &LlmConfig,
    mhc: &Dsv41MhcState,
    attn: &Dsv41Attn,
    li: usize,
    norm_buf: &DevBuf,
    xq_buf: &DevBuf,
    q_buf: &DevBuf,
    k_buf: &DevBuf,
    attn_out: &DevBuf,
    proj_out: &DevBuf,
    b: usize,
    start_pos: usize,
) -> Result<()> {
    attn.wq_a.matmul(s, norm_buf.ptr as *const f32, xq_buf.ptr, mhc.q_lora_buf.ptr as *mut f32, b)?;
    unsafe {
        ops_ext::rad_llm_rmsnorm(
            s,
            mhc.q_lora_buf.ptr as *const f32,
            attn.q_a_norm.ptr as *const f32,
            mhc.q_lora_buf.ptr as *mut f32,
            attn.wq_a.n_out as i32,
            b as i32,
            cfg.rms_eps,
            0.0,
        );
    }
    attn.wq_b.matmul(s, mhc.q_lora_buf.ptr as *const f32, xq_buf.ptr, q_buf.ptr as *mut f32, b)?;
    attn.wkv.matmul(s, norm_buf.ptr as *const f32, xq_buf.ptr, k_buf.ptr as *mut f32, b)?;

    let is_comp = attn.compress_ratio > 0;
    let (r_theta, yarn_orig, yarn_factor) = if is_comp {
        (cfg.compress_rope_theta, cfg.yarn_orig_ctx as i32, cfg.yarn_factor)
    } else {
        (cfg.rope_theta, 0, 1.0f32)
    };

    let own_comp = mhc.comp_slots.iter().find(|cs| cs.layer_id == li);
    let (comp_kv_in, comp_gate_in, comp_raw_kv, comp_raw_gate, comp_norm_w, comp_kv_dst, own_ratio) =
        if let Some(cs) = own_comp {
            cs.wkv.matmul(s, norm_buf.ptr as *const f32, xq_buf.ptr, mhc.comp_kv_tmp.ptr as *mut f32, b)?;
            let cg_in = if let Some(ref wg) = cs.wgate {
                wg.matmul(s, norm_buf.ptr as *const f32, xq_buf.ptr, mhc.comp_gate_tmp.ptr as *mut f32, b)?;
                mhc.comp_gate_tmp.ptr as *const f32
            } else {
                std::ptr::null()
            };
            (
                mhc.comp_kv_tmp.ptr as *const f32,
                cg_in,
                cs.raw_kv.as_ref().map(|d| d.ptr as *mut u16).unwrap_or(std::ptr::null_mut()),
                cs.raw_gate.as_ref().map(|d| d.ptr as *mut u16).unwrap_or(std::ptr::null_mut()),
                cs.norm.ptr as *const f32,
                cs.comp_kv.ptr as *mut u16,
                cs.ratio as i32,
            )
        } else {
            (
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
            )
        };

    unsafe {
        ops_ext::rad_llm_dsv41_kv_prep(
            s,
            q_buf.ptr as *mut f32,
            k_buf.ptr as *const f32,
            attn.kv_norm.ptr as *const f32,
            attn.local_kv_ring.ptr as *mut u16,
            comp_kv_in,
            comp_gate_in,
            comp_raw_kv,
            comp_raw_gate,
            comp_norm_w,
            comp_kv_dst,
            cfg.n_head as i32,
            cfg.head_dim as i32,
            cfg.rope_dim as i32,
            start_pos as i32,
            b as i32,
            attn.raw_ring as i32,
            own_ratio,
            r_theta,
            yarn_orig,
            yarn_factor,
            cfg.rms_eps,
        );
    }

    let (read_comp_ptr, read_comp_ratio) = if let Some(cidx) = attn.comp_slot_idx {
        let cs = &mhc.comp_slots[cidx];
        (cs.comp_kv.ptr as *const u16, cs.ratio as i32)
    } else {
        (std::ptr::null(), 0)
    };
    let sink_ptr = attn.sinks.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
    let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
    unsafe {
        ops_ext::rad_llm_dsv41_mqa_attn(
            s,
            q_buf.ptr as *const f32,
            attn.local_kv_ring.ptr as *const u16,
            read_comp_ptr,
            sink_ptr,
            attn_out.ptr as *mut f32,
            cfg.n_head as i32,
            cfg.head_dim as i32,
            cfg.rope_dim as i32,
            start_pos as i32,
            b as i32,
            attn.raw_ring as i32,
            cfg.swa_window as i32,
            read_comp_ratio,
            r_theta,
            yarn_orig,
            yarn_factor,
            scale,
        );
    }

    let total_q = cfg.n_head * cfg.head_dim;
    let total_mid = attn.o_groups * attn.o_lora_rank;
    for t in 0..b {
        for g in 0..attn.o_groups {
            let x_ptr = unsafe { (attn_out.ptr as *const f32).add(t * total_q + g * attn.group_in_dim) };
            let y_ptr = unsafe { (mhc.wo_mid_buf.ptr as *mut f32).add(t * total_mid + g * attn.o_lora_rank) };
            attn.wo_a_groups[g].matmul(s, x_ptr, xq_buf.ptr, y_ptr, 1)?;
        }
    }
    attn.wo_b.matmul(s, mhc.wo_mid_buf.ptr as *const f32, xq_buf.ptr, proj_out.ptr as *mut f32, b)?;
    Ok(())
}

fn dequant_engram_row(ggml_type: u32, raw: &[u8], dst: &mut [f32]) {
    let vals = dequant::dequant_gguf_to_f32(ggml_type, raw, dst.len());
    dst.copy_from_slice(&vals);
}

impl Dsv41EngramState {
    pub fn try_load(
        src: &WeightSource,
        cfg: &LlmConfig,
        lin_fmt: LinearFormat,
        max_batch: usize,
    ) -> Result<Option<Self>> {
        if std::env::var("RAD_NO_PLE").map(|v| v == "1").unwrap_or(false) {
            return Ok(None);
        }
        let WeightSource::Gguf(g, _, _) = src else {
            return Ok(None);
        };
        if cfg.ple_layers.is_empty() || !g.has_tensor("per_layer_token_embd.weight") {
            return Ok(None);
        }
        let mut layers = Vec::new();
        for (tidx, &lid) in cfg.ple_layers.iter().enumerate() {
            let lp = format!("blk.{lid}");
            if !src.has_tensor(&format!("{lp}.engram_kv.weight"))
                || !src.has_tensor(&format!("{lp}.engram_gate.weight"))
            {
                continue;
            }
            layers.push(Dsv41EngramLayer {
                layer_id: lid,
                table_idx: tidx,
                gate_w: src.load_f32_dev(&format!("{lp}.engram_gate.weight"))?,
                wkv: src.load_linear_gpu(&format!("{lp}.engram_kv.weight"), None, lin_fmt)?,
            });
        }
        if layers.is_empty() {
            return Ok(None);
        }
        let p = cfg.arch_name.as_str();
        let t = g
            .tensors
            .get("per_layer_token_embd.weight")
            .ok_or_else(|| anyhow!("missing per_layer_token_embd.weight"))?;
        let shard_path = g
            .tensor_shard_path("per_layer_token_embd.weight")
            .ok_or_else(|| anyhow!("missing shard path for per_layer_token_embd.weight"))?;
        let head_dim = t.dims[0] as usize;
        let table_rows = t.dims[1] as usize;
        let (blk_elems, blk_bytes) = rad_gguf::ggml_type_block(t.ggml_type);
        let row_bytes = ((head_dim as u64).div_ceil(blk_elems) * blk_bytes) as usize;
        let table_gb = (table_rows as f64 * row_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
        eprintln!(
            "rad: DeepSeek-V4.1 Engram streaming directly from SSD ({:.2} GB on disk, 0 MB VRAM table, bounded RAM LRU)",
            table_gb
        );
        let reader = SsdPleReader::open(shard_path, t.offset, table_rows, t.ggml_type, row_bytes, head_dim)?;
        let ngram_size = cfg.ple_ngram_size.max(4);
        let heads_per_ngram = g.kv_u64(&format!("{p}.ple.heads_per_ngram")).unwrap_or(8) as usize;
        let n_heads_per_layer = (ngram_size - 1) * heads_per_ngram;
        let multipliers = g
            .kv_u64_arr(&format!("{p}.ple.layer_multipliers"))
            .ok_or_else(|| anyhow!("missing {p}.ple.layer_multipliers"))?;
        let head_offsets = g
            .kv_u64_arr(&format!("{p}.ple.head_offsets"))
            .ok_or_else(|| anyhow!("missing {p}.ple.head_offsets"))?;
        let head_vocab_sizes = g
            .kv_u64_arr(&format!("{p}.ple.head_vocab_sizes"))
            .ok_or_else(|| anyhow!("missing {p}.ple.head_vocab_sizes"))?;
        let token_map: Vec<i64> = g
            .kv_i32_arr(&format!("{p}.engram.token_map"))
            .map(|v| v.into_iter().map(|x| x as i64).collect())
            .unwrap_or_else(|| (0..cfg.vocab_size as i64).collect());
        let pad_comp = token_map
            .get(cfg.engram_pad_token_id.max(0) as usize)
            .copied()
            .unwrap_or(0);
        let in_dim = n_heads_per_layer * head_dim;
        let d = cfg.n_embd;
        Ok(Some(Self {
            reader,
            head_dim,
            ngram_size,
            heads_per_ngram,
            n_heads_per_layer,
            token_map,
            pad_comp,
            multipliers,
            head_offsets,
            head_vocab_sizes,
            layers,
            tok_history: Vec::with_capacity(4096),
            host_in: vec![0.0f32; max_batch * in_dim],
            d_in: dev_alloc(max_batch * in_dim * 4)?,
            d_kv: dev_alloc(max_batch * 5 * d * 4)?,
            d,
        }))
    }

    pub fn reset(&mut self) {
        self.tok_history.clear();
    }

    pub fn set_pos(&mut self, pos: usize) {
        if self.tok_history.len() > pos {
            self.tok_history.truncate(pos);
        }
    }

    pub fn push_tokens(&mut self, start_pos: usize, tokens: &[i32]) {
        if self.tok_history.len() > start_pos {
            self.tok_history.truncate(start_pos);
        }
        self.tok_history.extend_from_slice(tokens);
    }

    pub fn apply_layer(
        &mut self,
        s: HipStream,
        layer_id: usize,
        streams: &DevBuf,
        xq_scratch: *mut core::ffi::c_void,
        start_pos: usize,
        b: usize,
        rms_eps: f32,
    ) -> Result<()> {
        let Some(el_idx) = self.layers.iter().position(|e| e.layer_id == layer_id) else {
            return Ok(());
        };
        let table_idx = self.layers[el_idx].table_idx;
        let m_base = table_idx * self.ngram_size;
        let h_base = table_idx * self.n_heads_per_layer;
        if m_base + self.ngram_size > self.multipliers.len()
            || h_base + self.n_heads_per_layer > self.head_offsets.len()
            || h_base + self.n_heads_per_layer > self.head_vocab_sizes.len()
        {
            return Ok(());
        }
        let in_dim = self.n_heads_per_layer * self.head_dim;
        for mr in 0..b {
            let pos = start_pos + mr;
            let mut c = [self.pad_comp; 8];
            for k in 0..self.ngram_size.min(8) {
                if pos >= k {
                    let tid = self.tok_history.get(pos - k).copied().unwrap_or(2).max(0) as usize;
                    c[k] = self.token_map.get(tid).copied().unwrap_or(self.pad_comp);
                }
            }
            let mut mix = c[0].wrapping_mul(self.multipliers[m_base] as i64);
            for ord in 1..self.ngram_size {
                mix ^= c[ord].wrapping_mul(self.multipliers[m_base + ord] as i64);
                let col0 = (ord - 1) * self.heads_per_ngram;
                for h in 0..self.heads_per_ngram {
                    let col = col0 + h;
                    let prime = self.head_vocab_sizes[h_base + col].max(1) as i64;
                    let row = (self.head_offsets[h_base + col] as i64 + mix.rem_euclid(prime)) as usize;
                    let dst_off = mr * in_dim + col * self.head_dim;
                    self.reader.read_row(
                        row,
                        &mut self.host_in[dst_off..dst_off + self.head_dim],
                        dequant_engram_row,
                    );
                }
            }
        }
        let raw = unsafe {
            std::slice::from_raw_parts(self.host_in.as_ptr() as *const u8, b * in_dim * 4)
        };
        dev_copy_from(&mut self.d_in, raw, Some(s))?;
        let el = &self.layers[el_idx];
        el.wkv.matmul(s, self.d_in.ptr as *const f32, xq_scratch, self.d_kv.ptr as *mut f32, b)?;
        unsafe {
            ops_ext::rad_llm_dsv41_engram_gate(
                s,
                streams.ptr as *mut f32,
                self.d_kv.ptr as *const f32,
                el.gate_w.ptr as *const f32,
                self.d as i32,
                b as i32,
                rms_eps,
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::config::{ActKind, ArchKind};
    use crate::arch::standard::StandardLlm;
    use crate::weights::{dev_alloc, dev_copy_from, dev_copy_to_host};
    use std::io::Write;
    use std::path::PathBuf;

    fn write_u32(buf: &mut Vec<u8>, v: u32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn write_i32(buf: &mut Vec<u8>, v: i32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn write_u64(buf: &mut Vec<u8>, v: u64) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn write_f32(buf: &mut Vec<u8>, v: f32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn write_str(buf: &mut Vec<u8>, s: &str) {
        write_u64(buf, s.len() as u64);
        buf.extend_from_slice(s.as_bytes());
    }
    fn kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
        write_str(buf, k);
        write_u32(buf, 8);
        write_str(buf, v);
    }
    fn kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
        write_str(buf, k);
        write_u32(buf, 4);
        write_u32(buf, v);
    }
    fn kv_u16(buf: &mut Vec<u8>, k: &str, v: u16) {
        write_str(buf, k);
        write_u32(buf, 2);
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn kv_f32(buf: &mut Vec<u8>, k: &str, v: f32) {
        write_str(buf, k);
        write_u32(buf, 6);
        write_f32(buf, v);
    }
    fn kv_arr_u32(buf: &mut Vec<u8>, k: &str, vals: &[u32]) {
        write_str(buf, k);
        write_u32(buf, 9);
        write_u32(buf, 4);
        write_u64(buf, vals.len() as u64);
        for &v in vals {
            write_u32(buf, v);
        }
    }
    fn kv_arr_i32(buf: &mut Vec<u8>, k: &str, vals: &[i32]) {
        write_str(buf, k);
        write_u32(buf, 9);
        write_u32(buf, 5);
        write_u64(buf, vals.len() as u64);
        for &v in vals {
            write_i32(buf, v);
        }
    }
    fn kv_arr_u64(buf: &mut Vec<u8>, k: &str, vals: &[u64]) {
        write_str(buf, k);
        write_u32(buf, 9);
        write_u32(buf, 10);
        write_u64(buf, vals.len() as u64);
        for &v in vals {
            write_u64(buf, v);
        }
    }
    fn kv_arr_f32(buf: &mut Vec<u8>, k: &str, vals: &[f32]) {
        write_str(buf, k);
        write_u32(buf, 9);
        write_u32(buf, 6);
        write_u64(buf, vals.len() as u64);
        for &v in vals {
            write_f32(buf, v);
        }
    }

    struct SynthTensor {
        name: String,
        dims: Vec<u64>,
        ggml_type: u32,
        data: Vec<u8>,
    }

    fn write_gguf_shard(path: &std::path::Path, kv_entries: &[(usize, Vec<u8>)], tensors: &[SynthTensor]) {
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        write_u32(&mut hdr, 3);
        write_u64(&mut hdr, tensors.len() as u64);
        write_u64(&mut hdr, kv_entries.len() as u64);
        for (_, kb) in kv_entries {
            hdr.extend_from_slice(kb);
        }
        let mut cur_off = 0u64;
        let mut offs = Vec::with_capacity(tensors.len());
        for t in tensors {
            let aligned = (cur_off + 31) & !31;
            offs.push(aligned);
            write_str(&mut hdr, &t.name);
            write_u32(&mut hdr, t.dims.len() as u32);
            for &d in &t.dims {
                write_u64(&mut hdr, d);
            }
            write_u32(&mut hdr, t.ggml_type);
            write_u64(&mut hdr, aligned);
            cur_off = aligned + t.data.len() as u64;
        }
        while (hdr.len() & 31) != 0 {
            hdr.push(0);
        }
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&hdr).unwrap();
        let mut written = 0u64;
        for (t, &off) in tensors.iter().zip(&offs) {
            if off > written {
                let pad = vec![0u8; (off - written) as usize];
                f.write_all(&pad).unwrap();
                written = off;
            }
            f.write_all(&t.data).unwrap();
            written += t.data.len() as u64;
        }
    }

    fn f32_tensor(name: &str, dims: &[u64], seed: u32, scale: f32) -> SynthTensor {
        let n: usize = dims.iter().map(|&d| d as usize).product();
        let mut s = seed.wrapping_add(0x9e3779b9);
        let mut data = Vec::with_capacity(n * 4);
        for _ in 0..n {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = (((s >> 8) as f32) / 16777216.0 - 0.5) * 2.0 * scale;
            data.extend_from_slice(&v.to_le_bytes());
        }
        SynthTensor { name: name.to_string(), dims: dims.to_vec(), ggml_type: 0, data }
    }

    fn ones_tensor(name: &str, dims: &[u64], val: f32) -> SynthTensor {
        let n: usize = dims.iter().map(|&d| d as usize).product();
        let mut data = Vec::with_capacity(n * 4);
        for _ in 0..n {
            data.extend_from_slice(&val.to_le_bytes());
        }
        SynthTensor { name: name.to_string(), dims: dims.to_vec(), ggml_type: 0, data }
    }

    fn raw_block_tensor(name: &str, dims: &[u64], ggml_type: u32, seed: u32) -> SynthTensor {
        let n: u64 = dims.iter().product();
        let (be, bb) = rad_gguf::ggml_type_block(ggml_type);
        let n_blk = n.div_ceil(be) as usize;
        let total = n_blk * (bb as usize);
        let mut data = vec![0u8; total];
        let mut s = seed.wrapping_add(0x13579bdf);
        for b in 0..n_blk {
            let base = b * (bb as usize);
            match ggml_type {
                20 => {
                    data[base] = 0x00;
                    data[base + 1] = 0x2c;
                    for j in 2..(bb as usize) {
                        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                        data[base + j] = (s >> 24) as u8;
                    }
                }
                19 => {
                    data[base] = 0x00;
                    data[base + 1] = 0x28;
                    for j in 2..(bb as usize) {
                        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                        data[base + j] = (s >> 24) as u8;
                    }
                }
                29 => {
                    for j in 0..(bb as usize) {
                        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                        data[base + j] = ((s >> 24) as u8) & 0x3f;
                    }
                }
                16 => {
                    data[base] = 0x00;
                    data[base + 1] = 0x28;
                    for j in 2..(bb as usize) {
                        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                        data[base + j] = (s >> 24) as u8;
                    }
                }
                _ => {}
            }
        }
        SynthTensor { name: name.to_string(), dims: dims.to_vec(), ggml_type, data }
    }

    #[test]
    fn dsv41_mhc_engram_router_and_clamp_parity() {
        let mut stream: HipStream = std::ptr::null_mut();
        assert_eq!(unsafe { rad_hip::hipStreamCreate(&mut stream) }, rad_hip::HIP_SUCCESS);

        let d = 64usize;
        let b = 2usize;
        let h_in: Vec<f32> = (0..b * d).map(|i| ((i as f32) * 0.031 - 0.5).sin()).collect();
        let d_streams = dev_alloc(b * 4 * d * 4).unwrap();
        let mut d_cur = dev_alloc(b * d * 4).unwrap();
        let raw_in = unsafe { std::slice::from_raw_parts(h_in.as_ptr() as *const u8, h_in.len() * 4) };
        dev_copy_from(&mut d_cur, raw_in, Some(stream)).unwrap();

        unsafe {
            ops_ext::rad_llm_dsv41_mhc_sinkhorn_mix(
                stream,
                d_streams.ptr as *mut f32,
                d_cur.ptr as *mut f32,
                std::ptr::null(),
                d as i32,
                b as i32,
                -1,
                1e-6,
            );
        }

        let mut h_coeff = vec![0.0f32; b * 24];
        for t in 0..b {
            for k in 0..24 {
                h_coeff[t * 24 + k] = ((t * 24 + k) as f32 * 0.17).cos() * 0.4;
            }
        }
        let h_base = vec![0.05f32; 24];
        let h_scale = vec![0.1f32, 0.2f32, 0.15f32];
        let h_norm_w = vec![1.0f32; d];
        let mut d_hc = dev_alloc(b * 24 * 4).unwrap();
        let mut d_base = dev_alloc(24 * 4).unwrap();
        let mut d_scale = dev_alloc(3 * 4).unwrap();
        let mut d_nw = dev_alloc(d * 4).unwrap();
        let d_pre_out = dev_alloc(b * 4 * 4).unwrap();
        let d_norm_out = dev_alloc(b * d * 4).unwrap();
        dev_copy_from(&mut d_hc, unsafe { std::slice::from_raw_parts(h_coeff.as_ptr() as *const u8, h_coeff.len() * 4) }, Some(stream)).unwrap();
        dev_copy_from(&mut d_base, unsafe { std::slice::from_raw_parts(h_base.as_ptr() as *const u8, h_base.len() * 4) }, Some(stream)).unwrap();
        dev_copy_from(&mut d_scale, unsafe { std::slice::from_raw_parts(h_scale.as_ptr() as *const u8, h_scale.len() * 4) }, Some(stream)).unwrap();
        dev_copy_from(&mut d_nw, unsafe { std::slice::from_raw_parts(h_norm_w.as_ptr() as *const u8, h_norm_w.len() * 4) }, Some(stream)).unwrap();

        unsafe {
            ops_ext::rad_llm_dsv41_mhc_pre_mix(
                stream,
                d_streams.ptr as *const f32,
                d_hc.ptr as *mut f32,
                d_base.ptr as *const f32,
                d_scale.ptr as *const f32,
                std::ptr::null(),
                d_nw.ptr as *const f32,
                d_pre_out.ptr as *mut f32,
                d_norm_out.ptr as *mut f32,
                d as i32,
                b as i32,
                1e-6,
                1e-6,
            );
            ops_ext::rad_llm_dsv41_mhc_sinkhorn_mix(
                stream,
                d_streams.ptr as *mut f32,
                d_norm_out.ptr as *mut f32,
                d_hc.ptr as *const f32,
                d as i32,
                b as i32,
                20,
                1e-6,
            );
            ops_ext::rad_llm_dsv41_mhc_sinkhorn_mix(
                stream,
                d_streams.ptr as *mut f32,
                d_cur.ptr as *mut f32,
                std::ptr::null(),
                d as i32,
                b as i32,
                0,
                1e-6,
            );
            rad_hip::hipStreamSynchronize(stream);
        }

        let mut h_out = vec![0.0f32; b * d];
        dev_copy_to_host(&d_cur, unsafe { std::slice::from_raw_parts_mut(h_out.as_mut_ptr() as *mut u8, h_out.len() * 4) }).unwrap();
        assert!(h_out.iter().all(|v| v.is_finite()));
        assert!(h_out.iter().any(|&v| v.abs() > 1e-4));

        let n_exp = 16usize;
        let topk = 4usize;
        let r_logits: Vec<f32> = (0..n_exp).map(|i| (i as f32) * 0.25 - 1.5).collect();
        let r_bias: Vec<f32> = (0..n_exp).map(|i| ((i as f32) * 0.7).sin() * 0.05).collect();
        let mut d_rl = dev_alloc(n_exp * 4).unwrap();
        let mut d_rb = dev_alloc(n_exp * 4).unwrap();
        let d_itop = dev_alloc(topk * 4).unwrap();
        let d_wtop = dev_alloc(topk * 4).unwrap();
        dev_copy_from(&mut d_rl, unsafe { std::slice::from_raw_parts(r_logits.as_ptr() as *const u8, r_logits.len() * 4) }, Some(stream)).unwrap();
        dev_copy_from(&mut d_rb, unsafe { std::slice::from_raw_parts(r_bias.as_ptr() as *const u8, r_bias.len() * 4) }, Some(stream)).unwrap();
        unsafe {
            ops_ext::rad_llm_moe_route_topk(
                stream,
                d_rl.ptr as *const f32,
                d_rb.ptr as *const f32,
                d_itop.ptr as *mut i32,
                d_wtop.ptr as *mut f32,
                n_exp as i32,
                topk as i32,
                1,
                2,
                1,
                1.5,
            );
            rad_hip::hipStreamSynchronize(stream);
        }
        let mut got_i = vec![0i32; topk];
        let mut got_w = vec![0.0f32; topk];
        dev_copy_to_host(&d_itop, unsafe { std::slice::from_raw_parts_mut(got_i.as_mut_ptr() as *mut u8, topk * 4) }).unwrap();
        dev_copy_to_host(&d_wtop, unsafe { std::slice::from_raw_parts_mut(got_w.as_mut_ptr() as *mut u8, topk * 4) }).unwrap();
        let w_sum: f32 = got_w.iter().sum();
        assert!((w_sum - 1.5).abs() < 1e-4, "sqrtsoftplus router sum={w_sum}");
        assert_eq!(got_i[0], 15);

        let g_vals = vec![50.0f32; 32];
        let u_vals = vec![-50.0f32; 32];
        let mut d_g = dev_alloc(32 * 4).unwrap();
        let mut d_u = dev_alloc(32 * 4).unwrap();
        let d_a = dev_alloc(32 * 4).unwrap();
        let d_xq = dev_alloc(64).unwrap();
        dev_copy_from(&mut d_g, unsafe { std::slice::from_raw_parts(g_vals.as_ptr() as *const u8, 128) }, Some(stream)).unwrap();
        dev_copy_from(&mut d_u, unsafe { std::slice::from_raw_parts(u_vals.as_ptr() as *const u8, 128) }, Some(stream)).unwrap();
        unsafe {
            ops_ext::rad_llm_act_mul_q8(stream, d_g.ptr as *const f32, d_u.ptr as *const f32, d_a.ptr as *mut f32, d_xq.ptr, 32, 1, ActKind::SwiGluClamped as i32, 0);
            rad_hip::hipStreamSynchronize(stream);
        }
        let mut got_a = vec![0.0f32; 32];
        dev_copy_to_host(&d_a, unsafe { std::slice::from_raw_parts_mut(got_a.as_mut_ptr() as *mut u8, 128) }).unwrap();
        let exp_a = (10.0f32 / (1.0f32 + (-10.0f32).exp())) * (-10.0f32);
        assert!((got_a[0] - exp_a).abs() < 1e-3, "clamped swiglu got {} expected {}", got_a[0], exp_a);

        let _ = stream;
    }

    #[test]
    fn dsv41_multishard_gguf_hybrid_end_to_end() {
        let dir: PathBuf = std::env::temp_dir().join(format!("rad_dsv41_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let n_layer = 4usize;
        let d = 256usize;
        let n_head = 4usize;
        let head_dim = 64usize;
        let q_lora = 64usize;
        let o_groups = 2usize;
        let o_lora = 64usize;
        let n_exp = 64usize;
        let n_ff_exp = 256usize;
        let n_ff_sh = 256usize;
        let vocab = 128usize;
        let eng_hd = 32usize;
        let eng_heads = 6usize;
        let eng_in = eng_heads * eng_hd;

        let p = "deepseek41";
        let mut kvs: Vec<(usize, Vec<u8>)> = Vec::new();
        let mut add_kv = |b: Vec<u8>| kvs.push((kvs.len(), b));
        let mut b = Vec::new(); kv_str(&mut b, "general.architecture", p); add_kv(b);
        let mut b = Vec::new(); kv_u16(&mut b, "split.no", 0); add_kv(b);
        let mut b = Vec::new(); kv_u16(&mut b, "split.count", 4); add_kv(b);
        let mut b = Vec::new(); kv_u32(&mut b, &format!("{p}.block_count"), n_layer as u32); add_kv(b);
        let mut b = Vec::new(); kv_u32(&mut b, &format!("{p}.embedding_length"), d as u32); add_kv(b);
        let mut b = Vec::new(); kv_u32(&mut b, &format!("{p}.context_length"), 2048); add_kv(b);
        let mut b = Vec::new(); kv_u32(&mut b, &format!("{p}.attention.head_count"), n_head as u32); add_kv(b);
        let mut b = Vec::new(); kv_u32(&mut b, &format!("{p}.attention.head_count_kv"), 1); add_kv(b);
        let mut b = Vec::new(); kv_u32(&mut b, &format!("{p}.attention.key_length"), head_dim as u32); add_kv(b);
        let mut b = Vec::new(); kv_u32(&mut b, &format!("{p}.attention.q_lora_rank"), q_lora as u32); add_kv(b);
        let mut b = Vec::new(); kv_u32(&mut b, &format!("{p}.attention.o_groups"), o_groups as u32); add_kv(b);
        let mut b = Vec::new(); kv_u32(&mut b, &format!("{p}.attention.o_lora_rank"), o_lora as u32); add_kv(b);
        let mut b = Vec::new(); kv_u32(&mut b, &format!("{p}.attention.sliding_window"), 16); add_kv(b);
        let mut b = Vec::new(); kv_u32(&mut b, &format!("{p}.rope.dimension_count"), 32); add_kv(b);
        let mut b = Vec::new(); kv_f32(&mut b, &format!("{p}.rope.freq_base"), 10000.0); add_kv(b);
        let mut b = Vec::new(); kv_f32(&mut b, &format!("{p}.attention.compress_rope_freq_base"), 100000.0); add_kv(b);
        let mut b = Vec::new(); kv_f32(&mut b, &format!("{p}.rope.scaling.factor"), 4.0); add_kv(b);
        let mut b = Vec::new(); kv_u32(&mut b, &format!("{p}.rope.scaling.original_context_length"), 1024); add_kv(b);
        let mut b = Vec::new(); kv_arr_u32(&mut b, &format!("{p}.attention.compress_ratios"), &[0, 0, 2, 1]); add_kv(b);
        let mut b = Vec::new(); kv_arr_u32(&mut b, &format!("{p}.attention.kv_source_layers"), &[2, 3]); add_kv(b);
        let mut b = Vec::new(); kv_u32(&mut b, &format!("{p}.expert_count"), n_exp as u32); add_kv(b);
        let mut b = Vec::new(); kv_u32(&mut b, &format!("{p}.expert_used_count"), 6); add_kv(b);
        let mut b = Vec::new(); kv_u32(&mut b, &format!("{p}.expert_feed_forward_length"), n_ff_exp as u32); add_kv(b);
        let mut b = Vec::new(); kv_u32(&mut b, &format!("{p}.expert_shared_feed_forward_length"), n_ff_sh as u32); add_kv(b);
        let mut b = Vec::new(); kv_u32(&mut b, &format!("{p}.expert_gating_func"), 4); add_kv(b);
        let mut b = Vec::new(); kv_f32(&mut b, &format!("{p}.expert_weights_scale"), 1.5); add_kv(b);
        let mut b = Vec::new(); kv_arr_f32(&mut b, &format!("{p}.swiglu_clamp_exp"), &[10.0, 10.0, 10.0, 10.0]); add_kv(b);
        let mut b = Vec::new(); kv_arr_f32(&mut b, &format!("{p}.swiglu_clamp_shexp"), &[10.0, 10.0, 10.0, 10.0]); add_kv(b);
        let mut b = Vec::new(); kv_u32(&mut b, &format!("{p}.hc.num_streams"), 4); add_kv(b);
        let mut b = Vec::new(); kv_u32(&mut b, &format!("{p}.hc.sinkhorn_iters"), 10); add_kv(b);
        let mut b = Vec::new(); kv_f32(&mut b, &format!("{p}.hc.rms_epsilon"), 1e-6); add_kv(b);
        let mut b = Vec::new(); kv_arr_u32(&mut b, &format!("{p}.ple.layers"), &[1, 3]); add_kv(b);
        let mut b = Vec::new(); kv_u32(&mut b, &format!("{p}.ple.ngram_size"), 4); add_kv(b);
        let mut b = Vec::new(); kv_u32(&mut b, &format!("{p}.ple.heads_per_ngram"), 2); add_kv(b);
        let mut b = Vec::new(); kv_arr_u64(&mut b, &format!("{p}.ple.layer_multipliers"), &[3, 5, 7, 11, 13, 17, 19, 23]); add_kv(b);
        let mut b = Vec::new(); kv_arr_u64(&mut b, &format!("{p}.ple.head_offsets"), &[0, 17, 34, 51, 68, 85, 102, 119, 136, 153, 170, 187]); add_kv(b);
        let mut b = Vec::new(); kv_arr_u64(&mut b, &format!("{p}.ple.head_vocab_sizes"), &[17; 12]); add_kv(b);
        let tok_map: Vec<i32> = (0..vocab as i32).collect();
        let mut b = Vec::new(); kv_arr_i32(&mut b, &format!("{p}.engram.token_map"), &tok_map); add_kv(b);
        let mut b = Vec::new(); kv_u32(&mut b, &format!("{p}.engram.pad_token_id"), 2); add_kv(b);

        let s1 = dir.join("DeepSeek-V4.1-Test-00001-of-00004.gguf");
        let s2 = dir.join("DeepSeek-V4.1-Test-00002-of-00004.gguf");
        let s3 = dir.join("DeepSeek-V4.1-Test-00003-of-00004.gguf");
        let s4 = dir.join("DeepSeek-V4.1-Test-00004-of-00004.gguf");

        write_gguf_shard(&s1, &kvs, &[]);

        let t_s2 = vec![
            f32_tensor("output.weight", &[d as u64, vocab as u64], 11, 0.05),
            ones_tensor("output_norm.weight", &[d as u64], 1.0),
        ];
        write_gguf_shard(&s2, &[], &t_s2);

        let t_s3 = vec![raw_block_tensor("per_layer_token_embd.weight", &[eng_hd as u64, 256], 20, 22)];
        write_gguf_shard(&s3, &[], &t_s3);

        let mut t_s4 = vec![f32_tensor("token_embd.weight", &[d as u64, vocab as u64], 33, 0.08)];
        for li in 0..n_layer {
            let lp = format!("blk.{li}");
            let seed = (li as u32 + 1) * 1000;
            t_s4.push(ones_tensor(&format!("{lp}.attn_norm.weight"), &[d as u64], 1.0));
            t_s4.push(ones_tensor(&format!("{lp}.ffn_norm.weight"), &[d as u64], 1.0));
            t_s4.push(f32_tensor(&format!("{lp}.attn_q_a.weight"), &[d as u64, q_lora as u64], seed + 1, 0.05));
            t_s4.push(ones_tensor(&format!("{lp}.attn_q_a_norm.weight"), &[q_lora as u64], 1.0));
            t_s4.push(f32_tensor(&format!("{lp}.attn_q_b.weight"), &[q_lora as u64, (n_head * head_dim) as u64], seed + 2, 0.05));
            t_s4.push(f32_tensor(&format!("{lp}.attn_kv.weight"), &[d as u64, head_dim as u64], seed + 3, 0.05));
            t_s4.push(ones_tensor(&format!("{lp}.attn_kv_a_norm.weight"), &[head_dim as u64], 1.0));
            t_s4.push(ones_tensor(&format!("{lp}.attn_sinks.weight"), &[n_head as u64], 0.1));
            let g_in = (n_head * head_dim) / o_groups;
            t_s4.push(f32_tensor(&format!("{lp}.attn_output_a.weight"), &[g_in as u64, (o_groups * o_lora) as u64], seed + 4, 0.05));
            t_s4.push(f32_tensor(&format!("{lp}.attn_output_b.weight"), &[(o_groups * o_lora) as u64, d as u64], seed + 5, 0.05));
            if li == 2 || li == 3 {
                t_s4.push(f32_tensor(&format!("{lp}.attn_compressor_kv.weight"), &[d as u64, head_dim as u64], seed + 6, 0.05));
                t_s4.push(ones_tensor(&format!("{lp}.attn_compressor_norm.weight"), &[head_dim as u64], 1.0));
                if li == 2 {
                    t_s4.push(f32_tensor(&format!("{lp}.attn_compressor_gate.weight"), &[d as u64, head_dim as u64], seed + 7, 0.05));
                }
            }
            t_s4.push(f32_tensor(&format!("{lp}.hc_attn_fn.weight"), &[(4 * d) as u64, 24], seed + 8, 0.02));
            t_s4.push(ones_tensor(&format!("{lp}.hc_attn_base.weight"), &[24], 0.0));
            t_s4.push(ones_tensor(&format!("{lp}.hc_attn_scale.weight"), &[3], 0.1));
            t_s4.push(f32_tensor(&format!("{lp}.hc_ffn_fn.weight"), &[(4 * d) as u64, 24], seed + 9, 0.02));
            t_s4.push(ones_tensor(&format!("{lp}.hc_ffn_base.weight"), &[24], 0.0));
            t_s4.push(ones_tensor(&format!("{lp}.hc_ffn_scale.weight"), &[3], 0.1));
            if li == 1 || li == 3 {
                t_s4.push(f32_tensor(&format!("{lp}.engram_gate.weight"), &[d as u64, 4], seed + 10, 0.05));
                t_s4.push(f32_tensor(&format!("{lp}.engram_kv.weight"), &[eng_in as u64, (5 * d) as u64], seed + 11, 0.05));
            }
            t_s4.push(f32_tensor(&format!("{lp}.ffn_gate_inp.weight"), &[d as u64, n_exp as u64], seed + 12, 0.05));
            t_s4.push(ones_tensor(&format!("{lp}.exp_probs_b.bias"), &[n_exp as u64], 0.0));
            t_s4.push(f32_tensor(&format!("{lp}.ffn_gate_shexp.weight"), &[d as u64, n_ff_sh as u64], seed + 13, 0.05));
            t_s4.push(f32_tensor(&format!("{lp}.ffn_up_shexp.weight"), &[d as u64, n_ff_sh as u64], seed + 14, 0.05));
            t_s4.push(f32_tensor(&format!("{lp}.ffn_down_shexp.weight"), &[n_ff_sh as u64, d as u64], seed + 15, 0.05));
            let (gt, ut, dt) = match li {
                0 => (16u32, 16u32, 16u32),
                1 => (19u32, 29u32, 19u32),
                _ => (29u32, 29u32, 29u32),
            };
            t_s4.push(raw_block_tensor(&format!("{lp}.ffn_gate_exps.weight"), &[d as u64, n_ff_exp as u64, n_exp as u64], gt, seed + 16));
            t_s4.push(raw_block_tensor(&format!("{lp}.ffn_up_exps.weight"), &[d as u64, n_ff_exp as u64, n_exp as u64], ut, seed + 17));
            t_s4.push(raw_block_tensor(&format!("{lp}.ffn_down_exps.weight"), &[n_ff_exp as u64, d as u64, n_exp as u64], dt, seed + 18));
        }
        write_gguf_shard(&s4, &[], &t_s4);

        std::env::set_var("RAD_SSD_STREAM", "1");
        std::env::set_var("RAD_SSD_CACHE_MB", "64");
        let mut llm = StandardLlm::load(&s1, 256, true).unwrap();
        std::env::remove_var("RAD_SSD_STREAM");
        std::env::remove_var("RAD_SSD_CACHE_MB");

        assert_eq!(llm.cfg.arch, ArchKind::DeepSeek41);
        assert_eq!(llm.cfg.moe_router_mode, 2);
        assert_eq!(llm.cfg.act_kind, ActKind::SwiGluClamped);
        assert!(llm.dsv41_mhc.is_some());
        assert!(llm.dsv41_engram.is_some());
        assert!(llm.host_embd.is_some());

        let mut tok = llm.prefill(&[1, 5, 9, 13, 17, 21]).unwrap();
        let logits1 = llm.copy_logits().unwrap();
        assert_eq!(logits1.len(), vocab);
        assert!(logits1.iter().all(|v| v.is_finite()));
        for _ in 0..4 {
            tok = llm.step(tok).unwrap();
            assert!((0..vocab as i32).contains(&tok));
        }

        let tok_again = llm.prefill(&[1, 5, 9, 13, 17, 21]).unwrap();
        let logits2 = llm.copy_logits().unwrap();
        assert_eq!(tok_again, logits1.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as i32);
        let max_diff = logits1.iter().zip(&logits2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "non-deterministic logits diff={max_diff}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
