use anyhow::Result;
use rad_hip::{DevBuf, HipStream};
use std::path::Path;
use crate::arch::config::{ActKind, LlmConfig};
use crate::arch::dsv41::{self, Dsv41Attn, Dsv41EngramState, Dsv41MhcState};
use crate::arch::gdn::{self, GdnAttn, HadamardCtx};
use crate::arch::mla::{self, MlaAttn};
use crate::arch::ops_ext;
use crate::arch::ple::PleState;
use crate::arch::q4hc::{self, HcState};
use crate::arch::qsa::QsaState;
use crate::ops;
use crate::weights::ssd_stream::{self, HostEmbedTable};
use crate::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, GpuLinear, LinearFormat, WeightSource};

pub struct DenseMlp {
    pub w_gate: GpuLinear,
    pub w_up: GpuLinear,
    pub w_down: GpuLinear,
    pub rot_in: bool,
    pub rot_down: bool,
}

pub(super) struct MoeFfn {
    pub(super) router: GpuLinear,
    pub(super) router_bias: Option<Vec<f32>>,
    pub(super) experts: Vec<DenseMlp>,
    pub(super) shared: Option<DenseMlp>,
    pub(super) shared_gate: Option<Vec<f32>>,
}

pub(super) enum StdFfn {
    Dense(DenseMlp),
    Moe(MoeFfn),
    MoeStacked(q4hc::StackedMoeFfn),
}

pub(super) struct GqaAttn {
    pub(super) wq: GpuLinear,
    pub(super) wk: GpuLinear,
    pub(super) wv: GpuLinear,
    pub(super) wo: GpuLinear,
    pub(super) attn_gate: Option<GpuLinear>,
    pub(super) q_has_gate: bool,
    pub(super) rot_in: bool,
    pub(super) rot_o: bool,
}

pub(super) struct ShortConvBlock {
    pub(super) in_proj: GpuLinear,
    pub(super) conv_w: DevBuf,
    pub(super) out_proj: GpuLinear,
    pub(super) l_cache: usize,
    pub(super) rot_in: bool,
    pub(super) rot_o: bool,
}

pub(super) enum StdAttn {
    Gqa(GqaAttn),
    Mla(MlaAttn),
    ShortConv(ShortConvBlock),
    Gdn(GdnAttn),
    Dsv41(Dsv41Attn),
}

pub(super) struct StdLayer {
    pub(super) attn_norm: DevBuf,
    pub(super) attn: StdAttn,
    pub(super) q_norm: Option<DevBuf>,
    pub(super) k_norm: Option<DevBuf>,
    pub(super) post_attn_norm: Option<DevBuf>,
    pub(super) ffn_norm: DevBuf,
    pub(super) post_ffn_norm: Option<DevBuf>,
    pub(super) ffn: StdFfn,
}

pub(super) struct StdKvLayer {
    pub(super) k: DevBuf,
    pub(super) v: DevBuf,
}

impl Drop for StdKvLayer {
    fn drop(&mut self) {
        StandardLlm::unregister_kv_ring(self.k.ptr);
        StandardLlm::unregister_tt_muse(self.k.ptr);
    }
}

pub struct GpuInPlaceSnap {
    pub owner_key: usize,
    pub salt: u64,
    pub has_ubt: bool,
    pub tokens: Vec<i32>,
    pub conv_buf: DevBuf,
    pub gdn_buf: DevBuf,
    pub qsa_raw_buf: DevBuf,
    pub last_cur_buf: DevBuf,
    pub logits_saved: DevBuf,
    pub logits_screened: bool,
    pub first_tok: i32,
    pub ple_prev_tokens: Vec<i32>,
    pub ple_conv_states: Vec<Vec<u8>>,
}

unsafe impl Send for GpuInPlaceSnap {}

pub static AUTO_SKIP_LAST_TAIL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static GPU_IN_PLACE_SNAP: std::sync::Mutex<Option<GpuInPlaceSnap>> = std::sync::Mutex::new(None);
static TT_MUSE_ENGINES: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashMap<usize, std::sync::Arc<rad_tenstorrent::muse_engine::TtMuseEngine>>>,
> = std::sync::OnceLock::new();

pub struct StandardLlm {
    pub cfg: LlmConfig,
    pub max_ctx: usize,
    pub pos: usize,
    pub kv_tq_bits: i32,
    pub(super) layer_offset: usize,
    pub(super) has_lm_head: bool,
    pub(super) ar_host_buf: Vec<f32>,
    pub(super) tok_embd: DevBuf,
    pub(super) tok_embd_fmt: i32,
    pub(super) embed_norm_ones: Option<DevBuf>,
    pub(super) out_norm: DevBuf,
    pub(super) lm_head: Option<GpuLinear>,
    pub(super) hadamard: Option<HadamardCtx>,
    pub(super) hc: Option<HcState>,
    pub(super) ple: Option<PleState>,
    pub(super) qsa: Option<QsaState>,
    pub(super) dsv41_mhc: Option<Dsv41MhcState>,
    pub(super) dsv41_engram: Option<Dsv41EngramState>,
    pub(super) host_embd: Option<HostEmbedTable>,
    pub(super) inv_embd: bool,
    pub(super) rot_lm_head: bool,
    pub(super) layers: Vec<StdLayer>,
    pub(super) kv: Vec<StdKvLayer>,
    pub(super) conv_states: Vec<Option<DevBuf>>,
    pub(super) gdn_ssm_states: Vec<Option<DevBuf>>,
    pub(super) cur: DevBuf,
    pub(super) norm_buf: DevBuf,
    pub(super) rot_buf: DevBuf,
    pub(super) q_buf: DevBuf,
    pub(super) q_full_buf: DevBuf,
    pub(super) k_buf: DevBuf,
    pub(super) v_buf: DevBuf,
    pub(super) bcx_buf: DevBuf,
    pub(super) gdn_qkv_conv_buf: DevBuf,
    pub(super) gdn_z_buf: DevBuf,
    pub(super) gdn_alpha_buf: DevBuf,
    pub(super) gdn_beta_buf: DevBuf,
    pub(super) head_gate_buf: DevBuf,
    pub(super) attn_out: DevBuf,
    pub(super) proj_out: DevBuf,
    pub(super) moe_accum: DevBuf,
    pub(super) router_logits: DevBuf,
    pub(super) gate_buf: DevBuf,
    pub(super) up_buf: DevBuf,
    pub(super) act_buf: DevBuf,
    pub(super) xq_buf: DevBuf,
    pub(super) logits_buf: DevBuf,
    pub(super) logits_screened: bool,
    pub(super) decode_graph_screened: bool,
    pub(super) last_head_idx: usize,
    pub(super) d_anchor_h: DevBuf,
    pub(super) anchor_tap_layers: Vec<usize>,
    pub(super) d_anchor_taps: Option<DevBuf>,
    pub(super) d_toks: DevBuf,
    pub(super) d_pos: DevBuf,
    pub(super) d_kv_pos: DevBuf,
    pub(super) d_mask: DevBuf,
    pub(super) d_arg: DevBuf,
    pub max_batch: usize,
    pub(super) stream: HipStream,
    pub(super) decode_graph: Option<rad_hip::CapturedGraph>,
    pub(super) graph_state: u8,
    pub(super) graph_capturing: bool,
    #[cfg(target_os = "macos")]
    pub(super) ane_prewarmed: bool,
    pub(super) multi: Option<crate::arch::standard_multi::StdMultiState>,
    pub(super) tree_state: Option<crate::arch::standard_tree::StdTreeState>,
    pub(super) stacked_moe_scratch: Option<q4hc::StackedMoeScratch>,
    pub(super) looped: Option<crate::arch::looped::LoopedQwen4State>,
    pub(super) prefill_cap: Option<crate::arch::prefix_cache::PrefillDevCap>,
    pub tp_world: usize,
    pub(super) tp_ar: std::sync::Mutex<Option<Box<dyn FnMut(&mut [f32], u32) -> Result<()> + Send>>>,
    pub(super) pending_embed_patches: Vec<(usize, Vec<f32>)>,
    pub(super) skip_last_layer_tail: u8,
    pub(super) seq0_clean: bool,
    pub tt_qwen4: Option<std::sync::Arc<rad_tenstorrent::qwen4_engine::TtQwen4Engine>>,
    pub(super) ple_prev_toks: Vec<Vec<i32>>,
    pub(super) tt_last_tree_tokens: Vec<i32>,
    pub(super) tt_last_pos0: usize,
}

pub static DECODE_MOE_TOPK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

unsafe impl Send for StandardLlm {}

pub(super) fn load_moe_ffn(
    src: &WeightSource,
    cfg: &LlmConfig,
    li: usize,
    is_gguf: bool,
    lin_fmt: LinearFormat,
) -> Result<MoeFfn> {
    let lp = &cfg.layer_prefix;
    if is_gguf {
        let p = format!("blk.{li}");
        let router = src.load_linear_gpu(&format!("{p}.ffn_gate_inp.weight"), None, LinearFormat::F32)?;
        let router_bias = if src.has_tensor(&format!("{p}.exp_probs_b.bias")) {
            Some(src.load_f32(&format!("{p}.exp_probs_b.bias"))?)
        } else {
            None
        };
        let gates = src.load_gguf_experts_3d(&format!("{p}.ffn_gate_exps.weight"), lin_fmt)?;
        let ups = src.load_gguf_experts_3d(&format!("{p}.ffn_up_exps.weight"), lin_fmt)?;
        let downs = src.load_gguf_experts_3d(&format!("{p}.ffn_down_exps.weight"), lin_fmt)?;
        let experts = gates
            .into_iter()
            .zip(ups)
            .zip(downs)
            .map(|((w_gate, w_up), w_down)| DenseMlp { w_gate, w_up, w_down, rot_in: false, rot_down: false })
            .collect();
        let shared = if src.has_tensor(&format!("{p}.ffn_gate_shexp.weight")) {
            Some(DenseMlp {
                w_gate: src.load_linear_gpu(&format!("{p}.ffn_gate_shexp.weight"), None, lin_fmt)?,
                w_up: src.load_linear_gpu(&format!("{p}.ffn_up_shexp.weight"), None, lin_fmt)?,
                w_down: src.load_linear_gpu(&format!("{p}.ffn_down_shexp.weight"), None, lin_fmt)?,
                rot_in: false,
                rot_down: false,
            })
        } else {
            None
        };
        let shared_gate = if src.has_tensor(&format!("{p}.ffn_gate_inp_shexp.weight")) {
            Some(src.load_f32(&format!("{p}.ffn_gate_inp_shexp.weight"))?)
        } else {
            None
        };
        Ok(MoeFfn { router, router_bias, experts, shared, shared_gate })
    } else {
        let p = format!("{lp}{li}");
        let moe_p = if src.has_tensor(&format!("{p}.block_sparse_moe.gate.weight")) {
            format!("{p}.block_sparse_moe")
        } else if src.has_tensor(&format!("{p}.feed_forward.router.weight")) || src.has_tensor(&format!("{p}.feed_forward.gate.weight")) {
            format!("{p}.feed_forward")
        } else if src.has_tensor(&format!("{p}.ffn.gate.weight")) || src.has_tensor(&format!("{p}.ffn.router.weight")) {
            format!("{p}.ffn")
        } else {
            format!("{p}.mlp")
        };
        let router = src.load_linear_first_of(
            &[
                &format!("{moe_p}.gate.weight"),
                &format!("{moe_p}.router.weight"),
            ],
            &[&format!("{moe_p}.gate.bias")],
            LinearFormat::F32,
        )?;
        let router_bias = src
            .first_existing(&[
                &format!("{moe_p}.gate.e_score_correction_bias"),
                &format!("{moe_p}.router.e_score_correction_bias"),
                &format!("{p}.router_biases"),
            ])
            .and_then(|n| src.load_f32(n).ok());
        let mut experts = Vec::with_capacity(cfg.n_expert);
        for e in 0..cfg.n_expert {
            let ep = format!("{moe_p}.experts.{e}");
            let w_gate = src.load_linear_first_of(
                &[&format!("{ep}.gate_proj.weight"), &format!("{ep}.w1.weight")],
                &[],
                lin_fmt,
            )?;
            let w_up = if cfg.act_kind == ActKind::SquaredReluClamped
                && src.first_existing(&[&format!("{ep}.up_proj.weight"), &format!("{ep}.w3.weight")]).is_none()
            {
                GpuLinear {
                    w: dev_alloc(16)?,
                    bias: None,
                    fmt: LinearFormat::F32,
                    n_out: w_gate.n_out,
                    n_in: w_gate.n_in,
                    lora: Vec::new(),
                }
            } else {
                src.load_linear_first_of(
                    &[&format!("{ep}.up_proj.weight"), &format!("{ep}.w3.weight")],
                    &[],
                    lin_fmt,
                )?
            };
            let w_down = src.load_linear_first_of(
                &[&format!("{ep}.down_proj.weight"), &format!("{ep}.w2.weight")],
                &[],
                lin_fmt,
            )?;
            experts.push(DenseMlp { w_gate, w_up, w_down, rot_in: false, rot_down: false });
        }
        let sh_p = if src.has_tensor(&format!("{moe_p}.shared_expert.gate_proj.weight")) || src.has_tensor(&format!("{moe_p}.shared_expert.w1.weight")) {
            Some(format!("{moe_p}.shared_expert"))
        } else if src.has_tensor(&format!("{moe_p}.shared_experts.gate_proj.weight")) || src.has_tensor(&format!("{moe_p}.shared_experts.w1.weight")) {
            Some(format!("{moe_p}.shared_experts"))
        } else if src.has_tensor(&format!("{p}.shared_experts.w1.weight")) {
            Some(format!("{p}.shared_experts"))
        } else {
            None
        };
        let shared = if let Some(sp) = sh_p {
            let w_gate = src.load_linear_first_of(&[&format!("{sp}.gate_proj.weight"), &format!("{sp}.w1.weight")], &[], lin_fmt)?;
            let w_up = if cfg.act_kind == ActKind::SquaredReluClamped
                && src.first_existing(&[&format!("{sp}.up_proj.weight"), &format!("{sp}.w3.weight")]).is_none()
            {
                GpuLinear {
                    w: dev_alloc(16)?,
                    bias: None,
                    fmt: LinearFormat::F32,
                    n_out: w_gate.n_out,
                    n_in: w_gate.n_in,
                    lora: Vec::new(),
                }
            } else {
                src.load_linear_first_of(&[&format!("{sp}.up_proj.weight"), &format!("{sp}.w3.weight")], &[], lin_fmt)?
            };
            let w_down = src.load_linear_first_of(&[&format!("{sp}.down_proj.weight"), &format!("{sp}.w2.weight")], &[], lin_fmt)?;
            Some(DenseMlp {
                w_gate,
                w_up,
                w_down,
                rot_in: false,
                rot_down: false,
            })
        } else {
            None
        };
        let shared_gate = src
            .first_existing(&[
                &format!("{moe_p}.shared_expert_gate.weight"),
                &format!("{moe_p}.shared_experts_gate.weight"),
            ])
            .and_then(|n| src.load_f32(n).ok());
        Ok(MoeFfn { router, router_bias, experts, shared, shared_gate })
    }
}

impl StandardLlm {
    pub fn load(path: &Path, max_ctx: usize, prefer_q4: bool) -> Result<Self> {
        Self::load_with_layers(path, max_ctx, prefer_q4, None, true, None)
    }

    pub fn has_gdn(&self) -> bool {
        self.layers.iter().any(|l| matches!(l.attn, StdAttn::Gdn(_)))
    }

    pub fn load_with_lora(path: &Path, max_ctx: usize, prefer_q4: bool, gguf_lora: Option<&Path>) -> Result<Self> {
        Self::load_with_layers(path, max_ctx, prefer_q4, None, true, gguf_lora)
    }

    pub fn load_encoder(path: &Path, max_ctx: usize, max_layers: usize, prefer_q4: bool) -> Result<Self> {
        Self::load_with_layers(path, max_ctx, prefer_q4, Some(max_layers), false, None)
    }

    fn should_use_tt_qwen4(cfg: &LlmConfig, load_lm_head: bool) -> bool {
        if !load_lm_head {
            return false;
        }
        let env_on = match std::env::var("RAD_TT_QWEN4_NATIVE") {
            Ok(v) => {
                let s = v.trim().to_ascii_lowercase();
                !(s == "0" || s == "false" || s == "no")
            }
            Err(_) => true,
        };
        env_on
            && rad_tenstorrent::resident::tt_resident_active()
            && cfg.arch == crate::arch::config::ArchKind::Qwen4Moe
            && cfg.n_embd == 2048
            && cfg.n_layer == 40
            && cfg.hc_mult == 4
            && cfg.n_expert > 0
            && cfg.n_expert <= 256
            && (cfg.n_expert % 32) == 0
            && rad_tenstorrent::qwen4_engine::TtQwen4Engine::available()
    }

    fn should_use_tt_muse(cfg: &LlmConfig, load_lm_head: bool) -> bool {
        if !load_lm_head {
            return false;
        }
        let env_on = match std::env::var("RAD_TT_MUSE_NATIVE") {
            Ok(v) => {
                let s = v.trim().to_ascii_lowercase();
                !(s == "0" || s == "false" || s == "no")
            }
            Err(_) => true,
        };
        env_on
            && rad_tenstorrent::resident::tt_resident_active()
            && cfg.arch == crate::arch::config::ArchKind::MuseGlimmer
            && cfg.n_expert == 0
            && cfg.n_head == 32
            && cfg.n_head_kv == 2
            && cfg.head_dim == 128
            && (cfg.n_embd % 32) == 0
            && (cfg.n_ff % 32) == 0
            && rad_tenstorrent::muse_engine::TtMuseEngine::available()
    }

    fn register_tt_muse(
        key_ptr: *mut core::ffi::c_void,
        eng: std::sync::Arc<rad_tenstorrent::muse_engine::TtMuseEngine>,
    ) {
        if key_ptr.is_null() {
            return;
        }
        let map = TT_MUSE_ENGINES.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
        if let Ok(mut g) = map.lock() {
            g.insert(key_ptr as usize, eng);
        }
    }

    fn unregister_tt_muse(key_ptr: *mut core::ffi::c_void) {
        if key_ptr.is_null() {
            return;
        }
        if let Some(map) = TT_MUSE_ENGINES.get() {
            if let Ok(mut g) = map.lock() {
                g.remove(&(key_ptr as usize));
            }
        }
    }

    pub fn tt_muse(&self) -> Option<std::sync::Arc<rad_tenstorrent::muse_engine::TtMuseEngine>> {
        let key_ptr = self.kv.first()?.k.ptr;
        if key_ptr.is_null() {
            return None;
        }
        let map = TT_MUSE_ENGINES.get()?;
        map.lock().ok()?.get(&(key_ptr as usize)).cloned()
    }

    pub fn tt_muse_verify_tree(
        &self,
        seq_id: usize,
        tok_ids: &[i32],
        parents: &[i32],
        depths: &[i32],
        anc_masks: &[u64],
        pos0: usize,
    ) -> Result<Option<Vec<i32>>> {
        let Some(tt) = self.tt_muse() else {
            return Ok(None);
        };
        let preds = tt
            .verify_tree(seq_id, tok_ids, parents, depths, anc_masks, pos0)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(Some(preds))
    }

    pub fn tt_muse_commit_tree(&self, seq_id: usize, path: &[i32], pos0: usize) -> Result<bool> {
        let Some(tt) = self.tt_muse() else {
            return Ok(false);
        };
        tt.commit_tree(seq_id, path, pos0)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(true)
    }

    pub fn tt_muse_step_decode_batch(
        &self,
        seq_ids: &[i32],
        tok_ids: &[i32],
        poss: &[i32],
    ) -> Result<Option<Vec<i32>>> {
        let Some(tt) = self.tt_muse() else {
            return Ok(None);
        };
        let next = tt
            .step_decode_batch(seq_ids, tok_ids, poss)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(Some(next))
    }

    pub fn tt_muse_dstreamer_draft(
        &self,
        seq_id: usize,
        anchor_tok: i32,
        pos0: usize,
        k_len: usize,
    ) -> Result<Option<Vec<i32>>> {
        let Some(tt) = self.tt_muse() else {
            return Ok(None);
        };
        if !tt.has_dstreamer() {
            return Ok(None);
        }
        let toks = tt
            .dstreamer_draft(seq_id, anchor_tok, pos0, k_len)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(Some(toks))
    }

    fn tt_muse_upload_dense(
        tt: &rad_tenstorrent::muse_engine::TtMuseEngine,
        src: &WeightSource,
        layer_idx: i32,
        slot: rad_tenstorrent::muse_engine::MuseDenseSlot,
        name: &str,
        fmt_bfp8: bool,
    ) -> Result<()> {
        let (bf16, n_out, n_in) = Self::tt_load_bf16_matrix(src, name)?;
        tt.upload_dense_bf16(layer_idx, slot, &bf16, n_out, n_in, fmt_bfp8, false)
            .map_err(|e| anyhow::anyhow!("{e}"))
    }

    fn tt_muse_upload_vec(
        tt: &rad_tenstorrent::muse_engine::TtMuseEngine,
        src: &WeightSource,
        layer_idx: i32,
        slot: rad_tenstorrent::muse_engine::MuseVecSlot,
        name: &str,
        add_val: f32,
    ) -> Result<()> {
        let mut vals = src.load_f32(name)?;
        if add_val != 0.0 {
            for v in &mut vals {
                *v += add_val;
            }
        }
        tt.upload_vec(layer_idx, slot, &vals)
            .map_err(|e| anyhow::anyhow!("{e}"))
    }

    fn upload_muse_to_tt(
        src: &WeightSource,
        cfg: &LlmConfig,
        tt: &rad_tenstorrent::muse_engine::TtMuseEngine,
    ) -> Result<()> {
        use rad_tenstorrent::muse_engine::{MuseDenseSlot, MuseVecSlot};
        let is_gguf = src.is_gguf();
        let lp = &cfg.layer_prefix;
        let wp = &cfg.weight_prefix;
        let hf_norm_add = if is_gguf { 0.0f32 } else { 1.0f32 };
        let emb_pref = format!("{wp}embed_tokens.weight");
        let emb_name = src
            .first_existing(&[
                "token_embd.weight",
                &emb_pref,
                "model.embed_tokens.weight",
                "embed_tokens.weight",
                "tok_embeddings.weight",
            ])
            .ok_or_else(|| anyhow::anyhow!("missing token embedding weight"))?;
        let (emb_bf16, emb_vocab, emb_dim) = Self::tt_load_bf16_matrix(src, emb_name)?;
        tt.upload_tok_embd(&emb_bf16, emb_vocab, emb_dim)
            .map_err(|e| anyhow::anyhow!("{e}"))?;

        let wp_norm = format!("{wp}norm.weight");
        if let Some(out_norm_name) = src.first_existing(&[
            "output_norm.weight",
            &wp_norm,
            "model.norm.weight",
            "norm.weight",
        ]) {
            let out_norm_add = if is_gguf { cfg.norm_weight_offset } else { hf_norm_add };
            Self::tt_muse_upload_vec(tt, src, 0, MuseVecSlot::OutNorm, out_norm_name, out_norm_add)?;
        } else {
            let ones = vec![1.0f32; cfg.n_embd];
            tt.upload_vec(0, MuseVecSlot::OutNorm, &ones)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
        }

        let lm_bfp8 = std::env::var("RAD_TT_LMHEAD_BFP8").map(|v| v == "1").unwrap_or(false);
        let dense_bfp8 = std::env::var("RAD_TT_DENSE_BFP8").map(|v| v == "1").unwrap_or(false);
        let ds_shortlist_en = std::env::var("RAD_TT_DS_SHORTLIST").map(|v| v != "0").unwrap_or(true);
        let ds_lm_bfp8 = std::env::var("RAD_TT_DS_LMHEAD_BFP8").map(|v| v == "1").unwrap_or(false);
        let upload_shortlist = |mat_bf16: &[u16], v_out: usize, v_in: usize| -> Result<()> {
            if !ds_shortlist_en || v_out < 65_536 {
                return Ok(());
            }
            let lim = 32_768usize.min(v_out);
            let ids: Vec<i32> = (0..lim).map(|tid| tid as i32).collect();
            let mut sub_bf16 = Vec::with_capacity(lim * v_in);
            for &tid in &ids {
                let row = tid as usize;
                sub_bf16.extend_from_slice(&mat_bf16[row * v_in..(row + 1) * v_in]);
            }
            tt.upload_ds_lm_head(&sub_bf16, &ids, lim, v_in, ds_lm_bfp8)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            Ok(())
        };

        if let Some(hn) = src.first_existing(&["output.weight", "lm_head.weight", "language_model.lm_head.weight"]) {
            drop(emb_bf16);
            let (lm_bf16, lm_out, lm_in) = Self::tt_load_bf16_matrix(src, hn)?;
            tt.upload_dense_bf16(0, MuseDenseSlot::LmHead, &lm_bf16, lm_out, lm_in, lm_bfp8, false)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            upload_shortlist(&lm_bf16, lm_out, lm_in)?;
        } else {
            tt.upload_dense_bf16(0, MuseDenseSlot::LmHead, &emb_bf16, emb_vocab, emb_dim, lm_bfp8, false)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            upload_shortlist(&emb_bf16, emb_vocab, emb_dim)?;
            drop(emb_bf16);
        }

        let qk_scale = if cfg.qk_scale_factor > 1.001 { cfg.qk_scale_factor } else { 3.87f32 };
        for i in 0..cfg.n_layer {
            let li = i as i32;
            if is_gguf {
                let p = format!("blk.{i}");
                let g_add = cfg.norm_weight_offset;
                Self::tt_muse_upload_vec(tt, src, li, MuseVecSlot::AttnNorm, &format!("{p}.attn_norm.weight"), g_add)?;
                if src.has_tensor(&format!("{p}.post_attention_norm.weight")) {
                    Self::tt_muse_upload_vec(tt, src, li, MuseVecSlot::PostAttnNorm, &format!("{p}.post_attention_norm.weight"), g_add)?;
                }
                Self::tt_muse_upload_vec(tt, src, li, MuseVecSlot::FfnNorm, &format!("{p}.ffn_norm.weight"), g_add)?;
                if src.has_tensor(&format!("{p}.post_ffw_norm.weight")) {
                    Self::tt_muse_upload_vec(tt, src, li, MuseVecSlot::PostFfnNorm, &format!("{p}.post_ffw_norm.weight"), g_add)?;
                }
                if src.has_tensor(&format!("{p}.attn_q_norm.weight")) {
                    Self::tt_muse_upload_vec(tt, src, li, MuseVecSlot::QNorm, &format!("{p}.attn_q_norm.weight"), 0.0)?;
                } else {
                    tt.upload_vec(li, MuseVecSlot::QNorm, &vec![qk_scale; cfg.head_dim])
                        .map_err(|e| anyhow::anyhow!("{e}"))?;
                }
                if src.has_tensor(&format!("{p}.attn_k_norm.weight")) {
                    Self::tt_muse_upload_vec(tt, src, li, MuseVecSlot::KNorm, &format!("{p}.attn_k_norm.weight"), 0.0)?;
                } else {
                    tt.upload_vec(li, MuseVecSlot::KNorm, &vec![1.0f32; cfg.head_dim])
                        .map_err(|e| anyhow::anyhow!("{e}"))?;
                }
                Self::tt_muse_upload_dense(tt, src, li, MuseDenseSlot::AttnQ, &format!("{p}.attn_q.weight"), dense_bfp8)?;
                Self::tt_muse_upload_dense(tt, src, li, MuseDenseSlot::AttnGate, &format!("{p}.attn_gate.weight"), dense_bfp8)?;
                Self::tt_muse_upload_dense(tt, src, li, MuseDenseSlot::AttnK, &format!("{p}.attn_k.weight"), dense_bfp8)?;
                Self::tt_muse_upload_dense(tt, src, li, MuseDenseSlot::AttnV, &format!("{p}.attn_v.weight"), dense_bfp8)?;
                Self::tt_muse_upload_dense(tt, src, li, MuseDenseSlot::AttnO, &format!("{p}.attn_output.weight"), dense_bfp8)?;
                Self::tt_muse_upload_dense(tt, src, li, MuseDenseSlot::FfnGate, &format!("{p}.ffn_gate.weight"), dense_bfp8)?;
                Self::tt_muse_upload_dense(tt, src, li, MuseDenseSlot::FfnUp, &format!("{p}.ffn_up.weight"), dense_bfp8)?;
                Self::tt_muse_upload_dense(tt, src, li, MuseDenseSlot::FfnDown, &format!("{p}.ffn_down.weight"), dense_bfp8)?;
            } else {
                let p = format!("{lp}{i}");
                Self::tt_muse_upload_vec(tt, src, li, MuseVecSlot::AttnNorm, &format!("{p}.input_layernorm.weight"), hf_norm_add)?;
                if src.has_tensor(&format!("{p}.post_attention_layernorm.weight")) {
                    Self::tt_muse_upload_vec(tt, src, li, MuseVecSlot::PostAttnNorm, &format!("{p}.post_attention_layernorm.weight"), hf_norm_add)?;
                }
                if src.has_tensor(&format!("{p}.pre_feedforward_layernorm.weight")) {
                    Self::tt_muse_upload_vec(tt, src, li, MuseVecSlot::FfnNorm, &format!("{p}.pre_feedforward_layernorm.weight"), hf_norm_add)?;
                } else {
                    Self::tt_muse_upload_vec(tt, src, li, MuseVecSlot::FfnNorm, &format!("{p}.post_attention_layernorm.weight"), hf_norm_add)?;
                }
                if src.has_tensor(&format!("{p}.post_feedforward_layernorm.weight")) {
                    Self::tt_muse_upload_vec(tt, src, li, MuseVecSlot::PostFfnNorm, &format!("{p}.post_feedforward_layernorm.weight"), hf_norm_add)?;
                } else if src.has_tensor(&format!("{p}.post_ffn_norm.weight")) {
                    Self::tt_muse_upload_vec(tt, src, li, MuseVecSlot::PostFfnNorm, &format!("{p}.post_ffn_norm.weight"), hf_norm_add)?;
                }
                if src.has_tensor(&format!("{p}.self_attn.q_norm.weight")) {
                    Self::tt_muse_upload_vec(tt, src, li, MuseVecSlot::QNorm, &format!("{p}.self_attn.q_norm.weight"), 0.0)?;
                } else {
                    tt.upload_vec(li, MuseVecSlot::QNorm, &vec![qk_scale; cfg.head_dim])
                        .map_err(|e| anyhow::anyhow!("{e}"))?;
                }
                if src.has_tensor(&format!("{p}.self_attn.k_norm.weight")) {
                    Self::tt_muse_upload_vec(tt, src, li, MuseVecSlot::KNorm, &format!("{p}.self_attn.k_norm.weight"), 0.0)?;
                } else {
                    tt.upload_vec(li, MuseVecSlot::KNorm, &vec![1.0f32; cfg.head_dim])
                        .map_err(|e| anyhow::anyhow!("{e}"))?;
                }
                Self::tt_muse_upload_dense(tt, src, li, MuseDenseSlot::AttnQ, &format!("{p}.self_attn.q_proj.weight"), dense_bfp8)?;
                Self::tt_muse_upload_dense(tt, src, li, MuseDenseSlot::AttnGate, &format!("{p}.self_attn.gate_proj.weight"), dense_bfp8)?;
                Self::tt_muse_upload_dense(tt, src, li, MuseDenseSlot::AttnK, &format!("{p}.self_attn.k_proj.weight"), dense_bfp8)?;
                Self::tt_muse_upload_dense(tt, src, li, MuseDenseSlot::AttnV, &format!("{p}.self_attn.v_proj.weight"), dense_bfp8)?;
                Self::tt_muse_upload_dense(tt, src, li, MuseDenseSlot::AttnO, &format!("{p}.self_attn.o_proj.weight"), dense_bfp8)?;
                Self::tt_muse_upload_dense(tt, src, li, MuseDenseSlot::FfnGate, &format!("{p}.mlp.gate_proj.weight"), dense_bfp8)?;
                Self::tt_muse_upload_dense(tt, src, li, MuseDenseSlot::FfnUp, &format!("{p}.mlp.up_proj.weight"), dense_bfp8)?;
                Self::tt_muse_upload_dense(tt, src, li, MuseDenseSlot::FfnDown, &format!("{p}.mlp.down_proj.weight"), dense_bfp8)?;
            }
        }
        Ok(())
    }

    fn tt_f32_to_bf16(v: f32) -> u16 {
        let u = v.to_bits();
        let lsb = (u >> 16) & 1;
        (u.wrapping_add(0x7FFFu32 + lsb) >> 16) as u16
    }

    fn tt_load_bf16_matrix(src: &WeightSource, name: &str) -> Result<(Vec<u16>, usize, usize)> {
        if let WeightSource::Gguf(g, _, _) = src {
            let t = g.tensors.get(name).ok_or_else(|| anyhow::anyhow!("missing gguf tensor {name}"))?;
            let bytes = g.tensor_bytes(name).ok_or_else(|| anyhow::anyhow!("missing gguf bytes {name}"))?;
            let n_in = t.dims[0] as usize;
            let n_out = t.dims[1] as usize;
            if t.ggml_type == 30 {
                let mut out = vec![0u16; n_out * n_in];
                for i in 0..out.len() {
                    out[i] = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
                }
                return Ok((out, n_out, n_in));
            }
            let (blk_elems, blk_bytes) = rad_gguf::ggml_type_block(t.ggml_type);
            let row_bytes = (n_in / blk_elems as usize) * blk_bytes as usize;
            let mut out = vec![0u16; n_out * n_in];
            let ggml_type = t.ggml_type;
            let n_thr = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(8)
                .clamp(1, 16)
                .min(n_out.max(1));
            let rows_per = (n_out + n_thr - 1) / n_thr;
            std::thread::scope(|sc| {
                for (ti, chunk) in out.chunks_mut(rows_per * n_in).enumerate() {
                    let r_start = ti * rows_per;
                    sc.spawn(move || {
                        for (lr, dst) in chunk.chunks_exact_mut(n_in).enumerate() {
                            let r = r_start + lr;
                            let vals = crate::weights::dequant::dequant_gguf_to_f32(
                                ggml_type,
                                &bytes[r * row_bytes..(r + 1) * row_bytes],
                                n_in,
                            );
                            for (d, &v) in dst.iter_mut().zip(vals.iter()) {
                                *d = Self::tt_f32_to_bf16(v);
                            }
                        }
                    });
                }
            });
            return Ok((out, n_out, n_in));
        }
        let sh = src.tensor_shape(name)?;
        let n_out = sh[0];
        let n_in = sh[1];
        let vals = src.load_f32(name)?;
        let out: Vec<u16> = vals.into_iter().map(Self::tt_f32_to_bf16).collect();
        Ok((out, n_out, n_in))
    }

    fn tt_upload_dense_f32(
        tt: &rad_tenstorrent::qwen4_engine::TtQwen4Engine,
        src: &WeightSource,
        layer_idx: i32,
        slot: rad_tenstorrent::qwen4_engine::BhDenseSlot,
        name: &str,
        fmt_bfp8: bool,
    ) -> Result<()> {
        let sh = src.tensor_shape(name)?;
        let vals = src.load_f32(name)?;
        tt.upload_dense_f32(layer_idx, slot, &vals, sh[0], sh[1], fmt_bfp8, false)
            .map_err(|e| anyhow::anyhow!("{e}"))
    }

    fn tt_upload_vec(
        tt: &rad_tenstorrent::qwen4_engine::TtQwen4Engine,
        src: &WeightSource,
        layer_idx: i32,
        slot: rad_tenstorrent::qwen4_engine::BhVecSlot,
        name: &str,
        add_val: f32,
    ) -> Result<()> {
        let mut vals = src.load_f32(name)?;
        if add_val != 0.0 {
            for v in &mut vals {
                *v += add_val;
            }
        }
        tt.upload_vec(layer_idx, slot, &vals)
            .map_err(|e| anyhow::anyhow!("{e}"))
    }

    fn upload_qwen4_to_tt(
        src: &WeightSource,
        cfg: &LlmConfig,
        tt: &rad_tenstorrent::qwen4_engine::TtQwen4Engine,
    ) -> Result<()> {
        use rad_tenstorrent::qwen4_engine::{BhDenseSlot, BhVecSlot};
        let is_gguf = src.is_gguf();
        let lp = &cfg.layer_prefix;
        let wp = &cfg.weight_prefix;
        let add_one = if !is_gguf && cfg.norm_weight_offset != 0.0 { cfg.norm_weight_offset } else { 0.0 };
        let emb_pref = format!("{wp}embed_tokens.weight");
        let emb_name = src
            .first_existing(&[
                "token_embd.weight",
                &emb_pref,
                "model.embed_tokens.weight",
                "embed_tokens.weight",
                "tok_embeddings.weight",
            ])
            .ok_or_else(|| anyhow::anyhow!("missing token embedding weight"))?;
        let (emb_bf16, emb_vocab, emb_dim) = Self::tt_load_bf16_matrix(src, emb_name)?;
        tt.upload_tok_embd(&emb_bf16, emb_vocab, emb_dim)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let wp_norm = format!("{wp}norm.weight");
        if let Some(out_norm_name) = src.first_existing(&[
            "output_norm.weight",
            &wp_norm,
            "model.norm.weight",
            "norm.weight",
        ]) {
            Self::tt_upload_vec(tt, src, 0, BhVecSlot::OutNorm, out_norm_name, add_one)?;
        } else {
            let ones = vec![1.0f32; cfg.n_embd];
            tt.upload_vec(0, BhVecSlot::OutNorm, &ones)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
        }
        let lm_bfp8 = std::env::var("RAD_TT_LMHEAD_BFP8").map(|v| v == "1").unwrap_or(false);
        let dense_bfp8 = std::env::var("RAD_TT_DENSE_BFP8").map(|v| v == "1").unwrap_or(false);
        let hc_bfp8 = std::env::var("RAD_TT_HC_BFP8").map(|v| v != "0").unwrap_or(false);
        if is_gguf {
            if src.has_tensor("output_hc_norm.weight") {
                Self::tt_upload_vec(tt, src, 0, BhVecSlot::OutHcNorm, "output_hc_norm.weight", 0.0)?;
            }
            if src.has_tensor("output_hc_down.weight") {
                Self::tt_upload_dense_f32(tt, src, 0, BhDenseSlot::OutHcDown, "output_hc_down.weight", hc_bfp8)?;
            }
            if src.has_tensor("output_hc_up.weight") {
                Self::tt_upload_dense_f32(tt, src, 0, BhDenseSlot::OutHcUp, "output_hc_up.weight", hc_bfp8)?;
            }
        } else {
            let mp = format!("{wp}hyper_connection_mixer");
            let mp_alt = "model.hyper_connection_mixer".to_string();
            let base = if src.has_tensor(&format!("{mp}.hc_norm.weight")) { mp } else { mp_alt };
            if src.has_tensor(&format!("{base}.hc_norm.weight")) {
                Self::tt_upload_vec(tt, src, 0, BhVecSlot::OutHcNorm, &format!("{base}.hc_norm.weight"), add_one)?;
            }
            if src.has_tensor(&format!("{base}.input_mix_weight_down.weight")) {
                Self::tt_upload_dense_f32(tt, src, 0, BhDenseSlot::OutHcDown, &format!("{base}.input_mix_weight_down.weight"), hc_bfp8)?;
            }
            if src.has_tensor(&format!("{base}.input_mix_weight_up.weight")) {
                Self::tt_upload_dense_f32(tt, src, 0, BhDenseSlot::OutHcUp, &format!("{base}.input_mix_weight_up.weight"), hc_bfp8)?;
            }
        }
        let ds_shortlist_en = std::env::var("RAD_TT_DS_SHORTLIST").map(|v| v != "0").unwrap_or(true);
        let ds_lm_bfp8 = std::env::var("RAD_TT_DS_LMHEAD_BFP8").map(|v| v == "1").unwrap_or(false);
        let upload_shortlist = |mat_bf16: &[u16], v_out: usize, v_in: usize| -> Result<()> {
            if !ds_shortlist_en || v_out < 65_536 {
                return Ok(());
            }
            static QWEN4_DRAFT_BITS: &[u8] = include_bytes!("../qwen4_draft_vocab.bin");
            let mut ids: Vec<i32> = Vec::with_capacity(64_000);
            if v_out == 248_320 {
                let pref = 49_152usize.min(v_out);
                let mut seen = vec![false; v_out];
                for tid in 0..pref {
                    seen[tid] = true;
                    ids.push(tid as i32);
                }
                for (bi, &byte) in QWEN4_DRAFT_BITS.iter().enumerate() {
                    if byte == 0 {
                        continue;
                    }
                    let base = bi * 8;
                    for bit in 0..8 {
                        if (byte & (1u8 << bit)) != 0 {
                            let tid = base + bit;
                            if tid < v_out && !seen[tid] {
                                seen[tid] = true;
                                ids.push(tid as i32);
                            }
                        }
                    }
                }
            } else {
                let lim = 32_768usize.min(v_out);
                for tid in 0..lim {
                    ids.push(tid as i32);
                }
            }
            if ids.len() >= 1024 && ids.len() < v_out {
                let mut sub_bf16 = Vec::with_capacity(ids.len() * v_in);
                for &tid in &ids {
                    let row = tid as usize;
                    sub_bf16.extend_from_slice(&mat_bf16[row * v_in..(row + 1) * v_in]);
                }
                tt.upload_ds_lm_head(&sub_bf16, &ids, ids.len(), v_in, ds_lm_bfp8)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
            }
            Ok(())
        };
        if let Some(hn) = src.first_existing(&["output.weight", "lm_head.weight", "language_model.lm_head.weight"]) {
            let (lm_bf16, lm_out, lm_in) = Self::tt_load_bf16_matrix(src, hn)?;
            tt.upload_dense_bf16(0, BhDenseSlot::LmHead, &lm_bf16, lm_out, lm_in, lm_bfp8, false)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            upload_shortlist(&lm_bf16, lm_out, lm_in)?;
        } else {
            tt.upload_dense_bf16(0, BhDenseSlot::LmHead, &emb_bf16, emb_vocab, emb_dim, lm_bfp8, false)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            upload_shortlist(&emb_bf16, emb_vocab, emb_dim)?;
        }
        drop(emb_bf16);
        for i in 0..cfg.n_layer {
            let li = i as i32;
            if is_gguf {
                let p = format!("blk.{i}");
                for (kind, ns, ds, us) in [
                    ("attn", BhVecSlot::HcAttnNorm, BhDenseSlot::HcAttnDown, BhDenseSlot::HcAttnUp),
                    ("ffn", BhVecSlot::HcFfnNorm, BhDenseSlot::HcFfnDown, BhDenseSlot::HcFfnUp),
                ] {
                    Self::tt_upload_vec(tt, src, li, ns, &format!("{p}.hc_{kind}_norm.weight"), 0.0)?;
                    let merged = format!("{p}.hc_{kind}_down_inject.weight");
                    if src.has_tensor(&merged) {
                        Self::tt_upload_dense_f32(tt, src, li, ds, &merged, hc_bfp8)?;
                    } else {
                        let dn_n = format!("{p}.hc_{kind}_down.weight");
                        let inj_n = format!("{p}.hc_{kind}_inject.weight");
                        let mut dn = src.load_f32(&dn_n)?;
                        let dsh = src.tensor_shape(&dn_n)?;
                        if src.has_tensor(&inj_n) {
                            let inj = src.load_f32(&inj_n)?;
                            let ish = src.tensor_shape(&inj_n)?;
                            dn.extend_from_slice(&inj);
                            tt.upload_dense_f32(li, ds, &dn, dsh[0] + ish[0], dsh[1], hc_bfp8, false)
                                .map_err(|e| anyhow::anyhow!("{e}"))?;
                        } else {
                            tt.upload_dense_f32(li, ds, &dn, dsh[0], dsh[1], hc_bfp8, false)
                                .map_err(|e| anyhow::anyhow!("{e}"))?;
                        }
                    }
                    Self::tt_upload_dense_f32(tt, src, li, us, &format!("{p}.hc_{kind}_up.weight"), hc_bfp8)?;
                }
                if src.has_tensor(&format!("{p}.ssm_conv1d.weight")) {
                    let n_k_heads = cfg.ssm_n_group.max(1);
                    let n_v_heads = cfg.ssm_dt_rank.max(1);
                    let gdn_hd = cfg.ssm_state_size.max(128);
                    let conv_dim = n_k_heads * gdn_hd * 2 + n_v_heads * gdn_hd;
                    let v_dim = n_v_heads * gdn_hd;
                    let qkv_gate_n = format!("{p}.attn_qkv_gate.weight");
                    if src.has_tensor(&qkv_gate_n) {
                        let sh = src.tensor_shape(&qkv_gate_n)?;
                        let n_in = sh[1];
                        let all = src.load_f32(&qkv_gate_n)?;
                        tt.upload_dense_f32(li, BhDenseSlot::GdnWqkv, &all[..conv_dim * n_in], conv_dim, n_in, dense_bfp8, false)
                            .map_err(|e| anyhow::anyhow!("{e}"))?;
                        tt.upload_dense_f32(li, BhDenseSlot::GdnWgate, &all[conv_dim * n_in..(conv_dim + v_dim) * n_in], v_dim, n_in, dense_bfp8, false)
                            .map_err(|e| anyhow::anyhow!("{e}"))?;
                    } else {
                        Self::tt_upload_dense_f32(tt, src, li, BhDenseSlot::GdnWqkv, &format!("{p}.attn_qkv.weight"), dense_bfp8)?;
                        Self::tt_upload_dense_f32(tt, src, li, BhDenseSlot::GdnWgate, &format!("{p}.attn_gate.weight"), dense_bfp8)?;
                    }
                    let ba_n = format!("{p}.ssm_beta_alpha.weight");
                    if src.has_tensor(&ba_n) {
                        Self::tt_upload_dense_f32(tt, src, li, BhDenseSlot::GdnWba, &ba_n, true)?;
                    } else {
                        let bn = format!("{p}.ssm_beta.weight");
                        let an = format!("{p}.ssm_alpha.weight");
                        let bsh = src.tensor_shape(&bn)?;
                        let ash = src.tensor_shape(&an)?;
                        let mut ba = src.load_f32(&bn)?;
                        ba.extend_from_slice(&src.load_f32(&an)?);
                        tt.upload_dense_f32(li, BhDenseSlot::GdnWba, &ba, bsh[0] + ash[0], bsh[1], true, false)
                            .map_err(|e| anyhow::anyhow!("{e}"))?;
                    }
                    Self::tt_upload_dense_f32(tt, src, li, BhDenseSlot::GdnWo, &format!("{p}.ssm_out.weight"), dense_bfp8)?;
                    Self::tt_upload_vec(tt, src, li, BhVecSlot::GdnConvW, &format!("{p}.ssm_conv1d.weight"), 0.0)?;
                    Self::tt_upload_vec(tt, src, li, BhVecSlot::GdnSsmA, &format!("{p}.ssm_a"), 0.0)?;
                    Self::tt_upload_vec(tt, src, li, BhVecSlot::GdnSsmDt, &format!("{p}.ssm_dt.bias"), 0.0)?;
                    Self::tt_upload_vec(tt, src, li, BhVecSlot::GdnSsmNorm, &format!("{p}.ssm_norm.weight"), 0.0)?;
                } else {
                    Self::tt_upload_dense_f32(tt, src, li, BhDenseSlot::GqaWq, &format!("{p}.attn_q.weight"), dense_bfp8)?;
                    Self::tt_upload_dense_f32(tt, src, li, BhDenseSlot::GqaWk, &format!("{p}.attn_k.weight"), dense_bfp8)?;
                    Self::tt_upload_dense_f32(tt, src, li, BhDenseSlot::GqaWv, &format!("{p}.attn_v.weight"), dense_bfp8)?;
                    Self::tt_upload_dense_f32(tt, src, li, BhDenseSlot::GqaWo, &format!("{p}.attn_output.weight"), dense_bfp8)?;
                    if src.has_tensor(&format!("{p}.attn_q_norm.weight")) {
                        Self::tt_upload_vec(tt, src, li, BhVecSlot::GqaQNorm, &format!("{p}.attn_q_norm.weight"), 0.0)?;
                    }
                    if src.has_tensor(&format!("{p}.attn_k_norm.weight")) {
                        Self::tt_upload_vec(tt, src, li, BhVecSlot::GqaKNorm, &format!("{p}.attn_k_norm.weight"), 0.0)?;
                    }
                    if src.has_tensor(&format!("{p}.indexer.q_proj.weight")) && src.has_tensor(&format!("{p}.indexer.k_proj.weight")) {
                        Self::tt_upload_dense_f32(tt, src, li, BhDenseSlot::GqaIdxQ, &format!("{p}.indexer.q_proj.weight"), true)?;
                        Self::tt_upload_dense_f32(tt, src, li, BhDenseSlot::GqaIdxK, &format!("{p}.indexer.k_proj.weight"), true)?;
                        if src.has_tensor(&format!("{p}.indexer.q_norm.weight")) {
                            Self::tt_upload_vec(tt, src, li, BhVecSlot::GqaIdxQNorm, &format!("{p}.indexer.q_norm.weight"), 0.0)?;
                        }
                        if src.has_tensor(&format!("{p}.indexer.k_norm.weight")) {
                            Self::tt_upload_vec(tt, src, li, BhVecSlot::GqaIdxKNorm, &format!("{p}.indexer.k_norm.weight"), 0.0)?;
                        }
                    }
                }
                let router_n = format!("{p}.ffn_gate_inp.weight");
                let sh_gw_n = format!("{p}.ffn_gate_inp_shexp.weight");
                if src.has_tensor(&sh_gw_n) {
                    let rsh = src.tensor_shape(&router_n)?;
                    let mut rw = src.load_f32(&router_n)?;
                    let gw = src.load_f32(&sh_gw_n)?;
                    rw.extend_from_slice(&gw);
                    tt.upload_dense_f32(li, BhDenseSlot::Router, &rw, rsh[0] + 1, rsh[1], true, false)
                        .map_err(|e| anyhow::anyhow!("{e}"))?;
                    Self::tt_upload_vec(tt, src, li, BhVecSlot::ShGateW, &sh_gw_n, 0.0)?;
                } else {
                    Self::tt_upload_dense_f32(tt, src, li, BhDenseSlot::Router, &router_n, true)?;
                }
                if src.has_tensor(&format!("{p}.ffn_gate_shexp.weight")) {
                    Self::tt_upload_dense_f32(tt, src, li, BhDenseSlot::ShGate, &format!("{p}.ffn_gate_shexp.weight"), false)?;
                    Self::tt_upload_dense_f32(tt, src, li, BhDenseSlot::ShUp, &format!("{p}.ffn_up_shexp.weight"), false)?;
                    Self::tt_upload_dense_f32(tt, src, li, BhDenseSlot::ShDown, &format!("{p}.ffn_down_shexp.weight"), false)?;
                }
                if src.has_tensor(&format!("{p}.ple_key.weight")) {
                    Self::tt_upload_dense_f32(tt, src, li, BhDenseSlot::PleKey, &format!("{p}.ple_key.weight"), true)?;
                    Self::tt_upload_dense_f32(tt, src, li, BhDenseSlot::PleVal, &format!("{p}.ple_value.weight"), true)?;
                    Self::tt_upload_vec(tt, src, li, BhVecSlot::PleNormKey, &format!("{p}.ple_norm_key.weight"), 0.0)?;
                    Self::tt_upload_vec(tt, src, li, BhVecSlot::PleNormQuery, &format!("{p}.ple_norm_query.weight"), 0.0)?;
                    Self::tt_upload_vec(tt, src, li, BhVecSlot::PleNormConv, &format!("{p}.ple_norm_conv.weight"), 0.0)?;
                    let cw_n = if src.has_tensor(&format!("{p}.ple_conv1d.weight")) {
                        format!("{p}.ple_conv1d.weight")
                    } else {
                        format!("{p}.ple_conv.weight")
                    };
                    Self::tt_upload_vec(tt, src, li, BhVecSlot::PleConvW, &cw_n, 0.0)?;
                }
                if let WeightSource::Gguf(g, _, _) = src {
                    let gn = format!("{p}.ffn_gate_exps.weight");
                    let un = format!("{p}.ffn_up_exps.weight");
                    let dn = format!("{p}.ffn_down_exps.weight");
                    let tg = g.tensors.get(&gn).ok_or_else(|| anyhow::anyhow!("missing gguf tensor {gn}"))?;
                    let tu = g.tensors.get(&un).ok_or_else(|| anyhow::anyhow!("missing gguf tensor {un}"))?;
                    let td = g.tensors.get(&dn).ok_or_else(|| anyhow::anyhow!("missing gguf tensor {dn}"))?;
                    let bg = g.tensor_bytes(&gn).ok_or_else(|| anyhow::anyhow!("missing gguf bytes {gn}"))?;
                    let bu = g.tensor_bytes(&un).ok_or_else(|| anyhow::anyhow!("missing gguf bytes {un}"))?;
                    let bd = g.tensor_bytes(&dn).ok_or_else(|| anyhow::anyhow!("missing gguf bytes {dn}"))?;
                    let n_embd = tg.dims[0] as usize;
                    let n_ff = tg.dims[1] as usize;
                    let n_exp = tg.dims[2] as usize;
                    let (ge_b, gb_b) = rad_gguf::ggml_type_block(tg.ggml_type);
                    let (ue_b, ub_b) = rad_gguf::ggml_type_block(tu.ggml_type);
                    let (de_b, db_b) = rad_gguf::ggml_type_block(td.ggml_type);
                    let g_src = (n_embd * n_ff / ge_b as usize) * gb_b as usize;
                    let u_src = (n_embd * n_ff / ue_b as usize) * ub_b as usize;
                    let d_src = (n_ff * n_embd / de_b as usize) * db_b as usize;
                    let n_elems = n_embd * n_ff;
                    for e in 0..n_exp {
                        let wg = crate::weights::dequant::dequant_gguf_to_f32(tg.ggml_type, &bg[e * g_src..(e + 1) * g_src], n_elems);
                        let wu = crate::weights::dequant::dequant_gguf_to_f32(tu.ggml_type, &bu[e * u_src..(e + 1) * u_src], n_elems);
                        let wd = crate::weights::dequant::dequant_gguf_to_f32(td.ggml_type, &bd[e * d_src..(e + 1) * d_src], n_elems);
                        tt.upload_moe_expert(i, e, &wg, &wu, &wd, n_ff, n_embd)
                            .map_err(|err| anyhow::anyhow!("{err}"))?;
                    }
                    tt.commit_moe_layer(i).map_err(|err| anyhow::anyhow!("{err}"))?;
                }
            } else {
                let p = format!("{lp}{i}");
                for (kind, ns, ds, us) in [
                    ("attn", BhVecSlot::HcAttnNorm, BhDenseSlot::HcAttnDown, BhDenseSlot::HcAttnUp),
                    ("mlp", BhVecSlot::HcFfnNorm, BhDenseSlot::HcFfnDown, BhDenseSlot::HcFfnUp),
                ] {
                    let hp = format!("{p}.{kind}_hyper_connection");
                    Self::tt_upload_vec(tt, src, li, ns, &format!("{hp}.hc_norm.weight"), add_one)?;
                    let dn_n = format!("{hp}.input_mix_weight_down.weight");
                    let inj_n = format!("{hp}.block_inject_weight.weight");
                    let mut dn = src.load_f32(&dn_n)?;
                    let dsh = src.tensor_shape(&dn_n)?;
                    if src.has_tensor(&inj_n) {
                        let inj = src.load_f32(&inj_n)?;
                        let ish = src.tensor_shape(&inj_n)?;
                        dn.extend_from_slice(&inj);
                        tt.upload_dense_f32(li, ds, &dn, dsh[0] + ish[0], dsh[1], hc_bfp8, false)
                            .map_err(|e| anyhow::anyhow!("{e}"))?;
                    } else {
                        tt.upload_dense_f32(li, ds, &dn, dsh[0], dsh[1], hc_bfp8, false)
                            .map_err(|e| anyhow::anyhow!("{e}"))?;
                    }
                    Self::tt_upload_dense_f32(tt, src, li, us, &format!("{hp}.input_mix_weight_up.weight"), hc_bfp8)?;
                }
                if src.has_tensor(&format!("{p}.linear_attn.in_proj_qkv.weight")) {
                    let gp = format!("{p}.linear_attn");
                    Self::tt_upload_dense_f32(tt, src, li, BhDenseSlot::GdnWqkv, &format!("{gp}.in_proj_qkv.weight"), dense_bfp8)?;
                    Self::tt_upload_dense_f32(tt, src, li, BhDenseSlot::GdnWgate, &format!("{gp}.in_proj_z.weight"), dense_bfp8)?;
                    let bn = format!("{gp}.in_proj_b.weight");
                    let an = format!("{gp}.in_proj_a.weight");
                    let bsh = src.tensor_shape(&bn)?;
                    let ash = src.tensor_shape(&an)?;
                    let mut ba = src.load_f32(&bn)?;
                    ba.extend_from_slice(&src.load_f32(&an)?);
                    tt.upload_dense_f32(li, BhDenseSlot::GdnWba, &ba, bsh[0] + ash[0], bsh[1], true, false)
                        .map_err(|e| anyhow::anyhow!("{e}"))?;
                    Self::tt_upload_dense_f32(tt, src, li, BhDenseSlot::GdnWo, &format!("{gp}.out_proj.weight"), dense_bfp8)?;
                    Self::tt_upload_vec(tt, src, li, BhVecSlot::GdnConvW, &format!("{gp}.conv1d.weight"), 0.0)?;
                    let a_log = src.load_f32(&format!("{gp}.A_log"))?;
                    let neg_exp_a: Vec<f32> = a_log.into_iter().map(|v| -v.exp()).collect();
                    tt.upload_vec(li, BhVecSlot::GdnSsmA, &neg_exp_a).map_err(|e| anyhow::anyhow!("{e}"))?;
                    Self::tt_upload_vec(tt, src, li, BhVecSlot::GdnSsmDt, &format!("{gp}.dt_bias"), 0.0)?;
                    Self::tt_upload_vec(tt, src, li, BhVecSlot::GdnSsmNorm, &format!("{gp}.norm.weight"), 0.0)?;
                } else {
                    Self::tt_upload_dense_f32(tt, src, li, BhDenseSlot::GqaWq, &format!("{p}.self_attn.q_proj.weight"), dense_bfp8)?;
                    Self::tt_upload_dense_f32(tt, src, li, BhDenseSlot::GqaWk, &format!("{p}.self_attn.k_proj.weight"), dense_bfp8)?;
                    Self::tt_upload_dense_f32(tt, src, li, BhDenseSlot::GqaWv, &format!("{p}.self_attn.v_proj.weight"), dense_bfp8)?;
                    Self::tt_upload_dense_f32(tt, src, li, BhDenseSlot::GqaWo, &format!("{p}.self_attn.o_proj.weight"), dense_bfp8)?;
                    if src.has_tensor(&format!("{p}.self_attn.q_norm.weight")) {
                        Self::tt_upload_vec(tt, src, li, BhVecSlot::GqaQNorm, &format!("{p}.self_attn.q_norm.weight"), 0.0)?;
                    }
                    if src.has_tensor(&format!("{p}.self_attn.k_norm.weight")) {
                        Self::tt_upload_vec(tt, src, li, BhVecSlot::GqaKNorm, &format!("{p}.self_attn.k_norm.weight"), 0.0)?;
                    }
                    let idx_p = if src.has_tensor(&format!("{p}.self_attn.indexer.q_proj.weight")) {
                        Some(format!("{p}.self_attn.indexer"))
                    } else if src.has_tensor(&format!("{p}.indexer.q_proj.weight")) {
                        Some(format!("{p}.indexer"))
                    } else {
                        None
                    };
                    if let Some(ip) = idx_p {
                        if src.has_tensor(&format!("{ip}.k_proj.weight")) {
                            Self::tt_upload_dense_f32(tt, src, li, BhDenseSlot::GqaIdxQ, &format!("{ip}.q_proj.weight"), true)?;
                            Self::tt_upload_dense_f32(tt, src, li, BhDenseSlot::GqaIdxK, &format!("{ip}.k_proj.weight"), true)?;
                            if src.has_tensor(&format!("{ip}.q_norm.weight")) {
                                Self::tt_upload_vec(tt, src, li, BhVecSlot::GqaIdxQNorm, &format!("{ip}.q_norm.weight"), 0.0)?;
                            }
                            if src.has_tensor(&format!("{ip}.k_norm.weight")) {
                                Self::tt_upload_vec(tt, src, li, BhVecSlot::GqaIdxKNorm, &format!("{ip}.k_norm.weight"), 0.0)?;
                            }
                        }
                    }
                }
                let moe_p = if src.has_tensor(&format!("{p}.block_sparse_moe.gate.weight")) {
                    format!("{p}.block_sparse_moe")
                } else if src.has_tensor(&format!("{p}.feed_forward.router.weight")) || src.has_tensor(&format!("{p}.feed_forward.gate.weight")) {
                    format!("{p}.feed_forward")
                } else if src.has_tensor(&format!("{p}.ffn.gate.weight")) || src.has_tensor(&format!("{p}.ffn.router.weight")) {
                    format!("{p}.ffn")
                } else {
                    format!("{p}.mlp")
                };
                let r_c1 = format!("{moe_p}.gate.weight");
                let r_c2 = format!("{moe_p}.router.weight");
                let r_name = src
                    .first_existing(&[&r_c1, &r_c2])
                    .ok_or_else(|| anyhow::anyhow!("missing router weight layer {i}"))?;
                let sgn1 = format!("{moe_p}.shared_expert_gate.weight");
                let sgn2 = format!("{moe_p}.shared_experts_gate.weight");
                if let Some(sgn) = src.first_existing(&[&sgn1, &sgn2]) {
                    let rsh = src.tensor_shape(r_name)?;
                    let mut rw = src.load_f32(r_name)?;
                    let gw = src.load_f32(sgn)?;
                    rw.extend_from_slice(&gw);
                    tt.upload_dense_f32(li, BhDenseSlot::Router, &rw, rsh[0] + 1, rsh[1], true, false)
                        .map_err(|e| anyhow::anyhow!("{e}"))?;
                    Self::tt_upload_vec(tt, src, li, BhVecSlot::ShGateW, sgn, 0.0)?;
                } else {
                    Self::tt_upload_dense_f32(tt, src, li, BhDenseSlot::Router, r_name, true)?;
                }
                let sh_p = if src.has_tensor(&format!("{moe_p}.shared_expert.gate_proj.weight")) || src.has_tensor(&format!("{moe_p}.shared_expert.w1.weight")) {
                    Some(format!("{moe_p}.shared_expert"))
                } else if src.has_tensor(&format!("{moe_p}.shared_experts.gate_proj.weight")) || src.has_tensor(&format!("{moe_p}.shared_experts.w1.weight")) {
                    Some(format!("{moe_p}.shared_experts"))
                } else if src.has_tensor(&format!("{p}.shared_experts.w1.weight")) {
                    Some(format!("{p}.shared_experts"))
                } else {
                    None
                };
                if let Some(sp) = sh_p {
                    let sg1 = format!("{sp}.gate_proj.weight");
                    let sg2 = format!("{sp}.w1.weight");
                    let su1 = format!("{sp}.up_proj.weight");
                    let su2 = format!("{sp}.w3.weight");
                    let sd1 = format!("{sp}.down_proj.weight");
                    let sd2 = format!("{sp}.w2.weight");
                    let sg = src.first_existing(&[&sg1, &sg2]).ok_or_else(|| anyhow::anyhow!("missing sh gate"))?;
                    let su = src.first_existing(&[&su1, &su2]).ok_or_else(|| anyhow::anyhow!("missing sh up"))?;
                    let sd = src.first_existing(&[&sd1, &sd2]).ok_or_else(|| anyhow::anyhow!("missing sh down"))?;
                    Self::tt_upload_dense_f32(tt, src, li, BhDenseSlot::ShGate, sg, false)?;
                    Self::tt_upload_dense_f32(tt, src, li, BhDenseSlot::ShUp, su, false)?;
                    Self::tt_upload_dense_f32(tt, src, li, BhDenseSlot::ShDown, sd, false)?;
                }
                let pl = format!("{p}.ple");
                if src.has_tensor(&format!("{pl}.key_proj.weight")) {
                    Self::tt_upload_dense_f32(tt, src, li, BhDenseSlot::PleKey, &format!("{pl}.key_proj.weight"), true)?;
                    Self::tt_upload_dense_f32(tt, src, li, BhDenseSlot::PleVal, &format!("{pl}.value_proj.weight"), true)?;
                    Self::tt_upload_vec(tt, src, li, BhVecSlot::PleNormKey, &format!("{pl}.norm_key.weight"), add_one)?;
                    Self::tt_upload_vec(tt, src, li, BhVecSlot::PleNormQuery, &format!("{pl}.norm_query.weight"), add_one)?;
                    Self::tt_upload_vec(tt, src, li, BhVecSlot::PleNormConv, &format!("{pl}.norm_conv.weight"), add_one)?;
                    let cw_n = if src.has_tensor(&format!("{pl}.conv1d.weight")) {
                        format!("{pl}.conv1d.weight")
                    } else {
                        format!("{pl}.conv1d_weight")
                    };
                    Self::tt_upload_vec(tt, src, li, BhVecSlot::PleConvW, &cw_n, 0.0)?;
                }
                for e in 0..cfg.n_expert {
                    let ep = format!("{moe_p}.experts.{e}");
                    let g1 = format!("{ep}.gate_proj.weight");
                    let g2 = format!("{ep}.w1.weight");
                    let u1 = format!("{ep}.up_proj.weight");
                    let u2 = format!("{ep}.w3.weight");
                    let d1 = format!("{ep}.down_proj.weight");
                    let d2 = format!("{ep}.w2.weight");
                    let gn = src.first_existing(&[&g1, &g2]).ok_or_else(|| anyhow::anyhow!("missing expert {e} gate"))?;
                    let un = src.first_existing(&[&u1, &u2]).ok_or_else(|| anyhow::anyhow!("missing expert {e} up"))?;
                    let dn = src.first_existing(&[&d1, &d2]).ok_or_else(|| anyhow::anyhow!("missing expert {e} down"))?;
                    let wg = src.load_f32(gn)?;
                    let wu = src.load_f32(un)?;
                    let wd = src.load_f32(dn)?;
                    tt.upload_moe_expert(i, e, &wg, &wu, &wd, cfg.n_ff_exp, cfg.n_embd)
                        .map_err(|err| anyhow::anyhow!("{err}"))?;
                }
                tt.commit_moe_layer(i).map_err(|err| anyhow::anyhow!("{err}"))?;
            }
            if i == 0 || (i + 1) % 10 == 0 {
                eprintln!("rad-tt-qwen4: uploaded layer {}/{}", i + 1, cfg.n_layer);
            }
        }
        Ok(())
    }

    fn load_with_layers(
        path: &Path,
        max_ctx: usize,
        prefer_q4: bool,
        layer_limit: Option<usize>,
        load_lm_head: bool,
        gguf_lora: Option<&Path>,
    ) -> Result<Self> {
        let src = WeightSource::open_with_lora(path, gguf_lora)?;
        let mut cfg = LlmConfig::detect(&src)?;
        if let Some(lim) = layer_limit {
            cfg.n_layer = cfg.n_layer.min(lim);
        }
        if Self::should_use_tt_muse(&cfg, load_lm_head) {
            let mut kv_tq_bits = Self::detect_kv_tq_bits(cfg.head_dim, load_lm_head);
            if kv_tq_bits == 0 && max_ctx > 32768 {
                kv_tq_bits = 4;
            }
            let swa_flags: Vec<u8> = (0..cfg.n_layer)
                .map(|li| {
                    let v = cfg.layer_is_swa.get(li).copied().unwrap_or((li % 4) != 3);
                    if v { 1u8 } else { 0u8 }
                })
                .collect();
            let ilv_bit: u8 = if cfg.rope_neox { 0u8 } else { 2u8 };
            let no_rope_flags: Vec<u8> = (0..cfg.n_layer)
                .map(|li| {
                    let v = cfg.layer_no_rope.get(li).copied().unwrap_or((li % 4) == 3);
                    (if v { 1u8 } else { 0u8 }) | ilv_bit
                })
                .collect();
            let swa_win = if cfg.swa_window > 0 { cfg.swa_window } else { 2048 };
            let qk_scale = if cfg.qk_scale_factor > 1.001 { cfg.qk_scale_factor } else { 3.87f32 };
            let out_mult = if (cfg.logit_scale - 1.0).abs() > 1e-6 {
                cfg.logit_scale
            } else {
                0.19611613513818404f32
            };
            let softcap = if cfg.final_logit_softcap > 0.0 { cfg.final_logit_softcap } else { 20.0f32 };
            if let Some(tt_raw) = rad_tenstorrent::muse_engine::TtMuseEngine::try_create(
                0,
                cfg.n_layer as i32,
                cfg.n_embd as i32,
                cfg.n_ff as i32,
                cfg.n_head as i32,
                cfg.n_head_kv as i32,
                cfg.head_dim as i32,
                cfg.vocab_size as i32,
                max_ctx as i32,
                swa_win as i32,
                cfg.rope_theta,
                cfg.rms_eps,
                cfg.post_norm_eps,
                qk_scale,
                out_mult,
                softcap,
                &swa_flags,
                &no_rope_flags,
            ) {
                let _ = tt_raw.set_kv_tq_bits(kv_tq_bits);
                struct TtMuseSuppressGuard;
                impl Drop for TtMuseSuppressGuard {
                    fn drop(&mut self) {
                        rad_tenstorrent::resident::set_tt_suppress_legacy_upload(false);
                    }
                }
                rad_tenstorrent::resident::set_tt_suppress_legacy_upload(true);
                let _sup_guard = TtMuseSuppressGuard;
                Self::upload_muse_to_tt(&src, &cfg, &tt_raw)?;
                let tt_arc = std::sync::Arc::new(tt_raw);
                let dummy_lin = |n_out: usize, n_in: usize| -> Result<GpuLinear> {
                    Ok(GpuLinear {
                        w: dev_alloc(16)?,
                        bias: None,
                        fmt: LinearFormat::F32,
                        n_out,
                        n_in,
                        lora: Vec::new(),
                    })
                };
                let mut layers = Vec::with_capacity(cfg.n_layer);
                let mut kv = Vec::with_capacity(cfg.n_layer);
                let mut conv_states = Vec::with_capacity(cfg.n_layer);
                let mut gdn_ssm_states = Vec::with_capacity(cfg.n_layer);
                for _ in 0..cfg.n_layer {
                    layers.push(StdLayer {
                        attn_norm: dev_alloc(16)?,
                        attn: StdAttn::Gqa(GqaAttn {
                            wq: dummy_lin(cfg.n_head * cfg.head_dim, cfg.n_embd)?,
                            wk: dummy_lin(cfg.n_head_kv * cfg.head_dim, cfg.n_embd)?,
                            wv: dummy_lin(cfg.n_head_kv * cfg.head_dim, cfg.n_embd)?,
                            wo: dummy_lin(cfg.n_embd, cfg.n_head * cfg.head_dim)?,
                            attn_gate: Some(dummy_lin(cfg.n_head * cfg.head_dim, cfg.n_embd)?),
                            q_has_gate: false,
                            rot_in: false,
                            rot_o: false,
                        }),
                        q_norm: None,
                        k_norm: None,
                        post_attn_norm: None,
                        ffn_norm: dev_alloc(16)?,
                        post_ffn_norm: None,
                        ffn: StdFfn::Dense(DenseMlp {
                            w_gate: dummy_lin(cfg.n_ff, cfg.n_embd)?,
                            w_up: dummy_lin(cfg.n_ff, cfg.n_embd)?,
                            w_down: dummy_lin(cfg.n_embd, cfg.n_ff)?,
                            rot_in: false,
                            rot_down: false,
                        }),
                    });
                    kv.push(StdKvLayer { k: dev_alloc(16)?, v: dev_alloc(16)? });
                    conv_states.push(None);
                    gdn_ssm_states.push(None);
                }
                if let Some(first_kv) = kv.first() {
                    Self::register_tt_muse(first_kv.k.ptr, tt_arc);
                }
                let mut stream: HipStream = std::ptr::null_mut();
                unsafe {
                    let rc = rad_hip::hipStreamCreate(&mut stream);
                    if rc != rad_hip::HIP_SUCCESS {
                        anyhow::bail!("hipStreamCreate failed rc={rc}");
                    }
                }
                eprintln!("rad-tt-muse: native on-device Blackhole Muse-Glimmer-1.5-30B engine READY");
                return Ok(Self {
                    cfg,
                    max_ctx,
                    pos: 0,
                    kv_tq_bits,
                    layer_offset: 0,
                    has_lm_head: true,
                    ar_host_buf: Vec::new(),
                    tok_embd: dev_alloc(16)?,
                    tok_embd_fmt: 0,
                    embed_norm_ones: None,
                    out_norm: dev_alloc(16)?,
                    lm_head: None,
                    hadamard: None,
                    hc: None,
                    ple: None,
                    qsa: None,
                    dsv41_mhc: None,
                    dsv41_engram: None,
                    host_embd: None,
                    inv_embd: false,
                    rot_lm_head: false,
                    layers,
                    kv,
                    conv_states,
                    gdn_ssm_states,
                    cur: dev_alloc(16)?,
                    norm_buf: dev_alloc(16)?,
                    rot_buf: dev_alloc(16)?,
                    q_buf: dev_alloc(16)?,
                    q_full_buf: dev_alloc(16)?,
                    k_buf: dev_alloc(16)?,
                    v_buf: dev_alloc(16)?,
                    bcx_buf: dev_alloc(16)?,
                    gdn_qkv_conv_buf: dev_alloc(16)?,
                    gdn_z_buf: dev_alloc(16)?,
                    gdn_alpha_buf: dev_alloc(16)?,
                    gdn_beta_buf: dev_alloc(16)?,
                    head_gate_buf: dev_alloc(16)?,
                    attn_out: dev_alloc(16)?,
                    proj_out: dev_alloc(16)?,
                    moe_accum: dev_alloc(16)?,
                    router_logits: dev_alloc(16)?,
                    gate_buf: dev_alloc(16)?,
                    up_buf: dev_alloc(16)?,
                    act_buf: dev_alloc(16)?,
                    xq_buf: dev_alloc(16)?,
                    logits_buf: dev_alloc(16)?,
                    logits_screened: false,
                    decode_graph_screened: false,
                    last_head_idx: 0,
                    d_anchor_h: dev_alloc(16)?,
                    anchor_tap_layers: Vec::new(),
                    d_anchor_taps: None,
                    d_toks: dev_alloc(16)?,
                    d_pos: dev_alloc(16)?,
                    d_kv_pos: dev_alloc(16)?,
                    d_mask: dev_alloc(16)?,
                    d_arg: dev_alloc(16)?,
                    max_batch: 2048,
                    stream,
                    decode_graph: None,
                    graph_state: 3,
                    graph_capturing: false,
                    #[cfg(target_os = "macos")]
                    ane_prewarmed: false,
                    multi: None,
                    tree_state: None,
                    stacked_moe_scratch: None,
                    looped: None,
                    prefill_cap: None,
                    tp_world: 1,
                    tp_ar: std::sync::Mutex::new(None),
                    pending_embed_patches: Vec::new(),
                    skip_last_layer_tail: 0,
                    seq0_clean: true,
                    tt_qwen4: None,
                    ple_prev_toks: Vec::new(),
                    tt_last_tree_tokens: Vec::new(),
                    tt_last_pos0: 0,
                });
            }
        }
        if Self::should_use_tt_qwen4(&cfg, load_lm_head) {
            let n_k_heads = cfg.ssm_n_group.max(1);
            let n_v_heads = cfg.ssm_dt_rank.max(1);
            let gdn_head_dim = cfg.ssm_state_size.max(128);
            let d_conv = cfg.ssm_d_conv.max(4);
            let hc_low_rank = if cfg.hc_low_rank > 0 { cfg.hc_low_rank } else { 256 };
            let topk = cfg.n_expert_used.max(1);
            let n_ff_exp = cfg.n_ff_exp;
            let n_ff_sh = cfg.n_ff_shared.max(cfg.n_ff_exp);
            let mut kv_tq_bits = Self::detect_kv_tq_bits(cfg.head_dim, load_lm_head);
            if kv_tq_bits == 0 && max_ctx > 32768 {
                kv_tq_bits = 4;
            }
            if let Some(tt_raw) = rad_tenstorrent::qwen4_engine::TtQwen4Engine::try_create(
                0,
                cfg.n_layer as i32,
                cfg.n_embd as i32,
                cfg.hc_mult as i32,
                hc_low_rank as i32,
                cfg.n_head as i32,
                cfg.n_head_kv as i32,
                cfg.head_dim as i32,
                cfg.rope_dim as i32,
                cfg.rope_theta,
                n_k_heads as i32,
                n_v_heads as i32,
                gdn_head_dim as i32,
                d_conv as i32,
                cfg.n_expert as i32,
                topk as i32,
                n_ff_exp as i32,
                n_ff_sh as i32,
                cfg.vocab_size as i32,
                max_ctx as i32,
                cfg.rms_eps,
            ) {
                let _ = tt_raw.set_kv_tq_bits(kv_tq_bits);
                struct TtSuppressGuard;
                impl Drop for TtSuppressGuard {
                    fn drop(&mut self) {
                        rad_tenstorrent::resident::set_tt_suppress_legacy_upload(false);
                    }
                }
                rad_tenstorrent::resident::set_tt_suppress_legacy_upload(true);
                let _sup_guard = TtSuppressGuard;
                Self::upload_qwen4_to_tt(&src, &cfg, &tt_raw)?;
                let tt_arc = std::sync::Arc::new(tt_raw);
                let ple = PleState::try_load(&src, &cfg, LinearFormat::Q4_0, 64)?;
                let ple_prev_toks = if let Some(ref p) = ple {
                    vec![vec![p.eos_token_id; p.n_prev()]]
                } else {
                    Vec::new()
                };
                let is_gguf = src.is_gguf();
                let lp = &cfg.layer_prefix;
                let dummy_lin = |n_out: usize, n_in: usize| -> Result<GpuLinear> {
                    Ok(GpuLinear {
                        w: dev_alloc(16)?,
                        bias: None,
                        fmt: LinearFormat::F32,
                        n_out,
                        n_in,
                        lora: Vec::new(),
                    })
                };
                let mut layers = Vec::with_capacity(cfg.n_layer);
                let mut kv = Vec::with_capacity(cfg.n_layer);
                let mut conv_states = Vec::with_capacity(cfg.n_layer);
                let mut gdn_ssm_states = Vec::with_capacity(cfg.n_layer);
                for i in 0..cfg.n_layer {
                    let is_gdn = if is_gguf {
                        src.has_tensor(&format!("blk.{i}.ssm_conv1d.weight"))
                    } else {
                        src.has_tensor(&format!("{lp}{i}.linear_attn.in_proj_qkv.weight"))
                    };
                    let attn = if is_gdn {
                        StdAttn::Gdn(GdnAttn {
                            wqkv: dummy_lin(n_k_heads * gdn_head_dim * 2 + n_v_heads * gdn_head_dim, cfg.n_embd)?,
                            wgate: dummy_lin(n_v_heads * gdn_head_dim, cfg.n_embd)?,
                            walpha: dummy_lin(n_v_heads, cfg.n_embd)?,
                            wbeta: dummy_lin(n_v_heads, cfg.n_embd)?,
                            conv_w: dev_alloc(16)?,
                            ssm_a: dev_alloc(16)?,
                            ssm_dt: dev_alloc(16)?,
                            ssm_norm: dev_alloc(16)?,
                            wo: dummy_lin(cfg.n_embd, n_v_heads * gdn_head_dim)?,
                            n_k_heads,
                            n_v_heads,
                            head_dim: gdn_head_dim,
                            d_conv,
                            rot_in: false,
                            rot_o: false,
                            v_grouped: !is_gguf,
                        })
                    } else {
                        StdAttn::Gqa(GqaAttn {
                            wq: dummy_lin(cfg.n_head * cfg.head_dim, cfg.n_embd)?,
                            wk: dummy_lin(cfg.n_head_kv * cfg.head_dim, cfg.n_embd)?,
                            wv: dummy_lin(cfg.n_head_kv * cfg.head_dim, cfg.n_embd)?,
                            wo: dummy_lin(cfg.n_embd, cfg.n_head * cfg.head_dim)?,
                            attn_gate: None,
                            q_has_gate: false,
                            rot_in: false,
                            rot_o: false,
                        })
                    };
                    layers.push(StdLayer {
                        attn_norm: dev_alloc(16)?,
                        attn,
                        q_norm: None,
                        k_norm: None,
                        post_attn_norm: None,
                        ffn_norm: dev_alloc(16)?,
                        post_ffn_norm: None,
                        ffn: StdFfn::Dense(DenseMlp {
                            w_gate: dummy_lin(n_ff_exp, cfg.n_embd)?,
                            w_up: dummy_lin(n_ff_exp, cfg.n_embd)?,
                            w_down: dummy_lin(cfg.n_embd, n_ff_exp)?,
                            rot_in: false,
                            rot_down: false,
                        }),
                    });
                    kv.push(StdKvLayer { k: dev_alloc(16)?, v: dev_alloc(16)? });
                    conv_states.push(None);
                    gdn_ssm_states.push(None);
                }
                let mut stream: HipStream = std::ptr::null_mut();
                unsafe {
                    let rc = rad_hip::hipStreamCreate(&mut stream);
                    if rc != rad_hip::HIP_SUCCESS {
                        anyhow::bail!("hipStreamCreate failed rc={rc}");
                    }
                }
                eprintln!("rad-tt-qwen4: native on-device Blackhole Qwen4-35B-A3B engine READY");
                return Ok(Self {
                    cfg,
                    max_ctx,
                    pos: 0,
                    kv_tq_bits,
                    layer_offset: 0,
                    has_lm_head: true,
                    ar_host_buf: Vec::new(),
                    tok_embd: dev_alloc(16)?,
                    tok_embd_fmt: 0,
                    embed_norm_ones: None,
                    out_norm: dev_alloc(16)?,
                    lm_head: None,
                    hadamard: None,
                    hc: None,
                    ple,
                    qsa: None,
                    dsv41_mhc: None,
                    dsv41_engram: None,
                    host_embd: None,
                    inv_embd: false,
                    rot_lm_head: false,
                    layers,
                    kv,
                    conv_states,
                    gdn_ssm_states,
                    cur: dev_alloc(16)?,
                    norm_buf: dev_alloc(16)?,
                    rot_buf: dev_alloc(16)?,
                    q_buf: dev_alloc(16)?,
                    q_full_buf: dev_alloc(16)?,
                    k_buf: dev_alloc(16)?,
                    v_buf: dev_alloc(16)?,
                    bcx_buf: dev_alloc(16)?,
                    gdn_qkv_conv_buf: dev_alloc(16)?,
                    gdn_z_buf: dev_alloc(16)?,
                    gdn_alpha_buf: dev_alloc(16)?,
                    gdn_beta_buf: dev_alloc(16)?,
                    head_gate_buf: dev_alloc(16)?,
                    attn_out: dev_alloc(16)?,
                    proj_out: dev_alloc(16)?,
                    moe_accum: dev_alloc(16)?,
                    router_logits: dev_alloc(16)?,
                    gate_buf: dev_alloc(16)?,
                    up_buf: dev_alloc(16)?,
                    act_buf: dev_alloc(16)?,
                    xq_buf: dev_alloc(16)?,
                    logits_buf: dev_alloc(16)?,
                    logits_screened: false,
                    decode_graph_screened: false,
                    last_head_idx: 0,
                    d_anchor_h: dev_alloc(16)?,
                    anchor_tap_layers: Vec::new(),
                    d_anchor_taps: None,
                    d_toks: dev_alloc(16)?,
                    d_pos: dev_alloc(16)?,
                    d_kv_pos: dev_alloc(16)?,
                    d_mask: dev_alloc(16)?,
                    d_arg: dev_alloc(16)?,
                    max_batch: 1024,
                    stream,
                    decode_graph: None,
                    graph_state: 3,
                    graph_capturing: false,
                    #[cfg(target_os = "macos")]
                    ane_prewarmed: false,
                    multi: None,
                    tree_state: None,
                    stacked_moe_scratch: None,
                    looped: None,
                    prefill_cap: None,
                    tp_world: 1,
                    tp_ar: std::sync::Mutex::new(None),
                    pending_embed_patches: Vec::new(),
                    skip_last_layer_tail: 0,
                    seq0_clean: true,
                    tt_qwen4: Some(tt_arc),
                    ple_prev_toks,
                    tt_last_tree_tokens: Vec::new(),
                    tt_last_pos0: 0,
                });
            }
        }
        let vram_before_load = rad_hip::mem_info(rad_hip::get_device().unwrap_or(0))
            .map(|(f, _)| f)
            .unwrap_or(16usize << 30);
        let raw_iq_ok = unsafe { ops_ext::rad_llm_moe_iq_supported() != 0 };
        let tt_active = rad_tenstorrent::resident::tt_resident_active();
        let auto_ssd = if tt_active {
            false
        } else if let WeightSource::Gguf(ref g, _, _) = src {
            let (est_exp, est_dense) = ssd_stream::estimate_gguf_moe_bytes(g, cfg.n_layer, raw_iq_ok);
            let trig = ssd_stream::should_auto_ssd_stream(est_exp, est_dense);
            if trig && !ssd_stream::ssd_stream_enabled() {
                eprintln!(
                    "rad: auto-enabling hybrid VRAM+RAM+SSD streaming (experts {:.2} GB + dense {:.2} GB > VRAM budget)",
                    est_exp as f64 / (1024.0 * 1024.0 * 1024.0),
                    est_dense as f64 / (1024.0 * 1024.0 * 1024.0)
                );
            }
            trig
        } else {
            false
        };
        let mut default_batch = 512usize;
        let mut free_b: usize = 0;
        let mut total_b: usize = 0;
        if unsafe { rad_hip::hipMemGetInfo(&mut free_b, &mut total_b) } == rad_hip::HIP_SUCCESS {
            if auto_ssd {
                default_batch = if ssd_stream::max_vram_mb_env().map(|m| m <= 12288).unwrap_or(false) || total_b <= (18usize << 30) {
                    128
                } else {
                    256
                };
            } else if cfg!(target_os = "macos") && cfg.n_expert > 0 && total_b >= 28 * 1024 * 1024 * 1024 {
                default_batch = 2048;
            } else if total_b >= 90 * 1024 * 1024 * 1024 {
                default_batch = 8192;
            } else if total_b >= 60 * 1024 * 1024 * 1024 {
                default_batch = 4096;
            } else if total_b >= 28 * 1024 * 1024 * 1024 {
                default_batch = 4096;
            } else if total_b >= 20 * 1024 * 1024 * 1024 {
                default_batch = 1024;
            } else if free_b < 2 * 1024 * 1024 * 1024 {
                default_batch = 256;
            }
        }
        let env_batch = std::env::var("RAD_PREFILL_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v >= 64)
            .unwrap_or(default_batch);
        let max_batch = if cfg!(target_os = "macos") && total_b >= (60usize << 30) {
            env_batch.max(64)
        } else {
            env_batch.min(max_ctx.max(64))
        };
        let is_nvfp4_hf = !src.is_gguf()
            && src.has_tensor(&format!("{}0.mlp.experts.0.gate_proj.weight_scale_2", cfg.layer_prefix))
            && unsafe { ops_ext::rad_llm_moe_nvfp4_supported() != 0 };
        let lin_fmt = if tt_active || ((prefer_q4 || auto_ssd) && !is_nvfp4_hf) { LinearFormat::Q4_0 } else { LinearFormat::Q8_0 };
        let nv_dq4 = if is_nvfp4_hf { std::env::var("RAD_NVFP4_DENSE_Q4").ok().and_then(|s| s.parse::<u8>().ok()).unwrap_or(0) } else { 0 };
        let gqa_fmt = if nv_dq4 == 3 { LinearFormat::Q4_0 } else { lin_fmt };
        let wp = &cfg.weight_prefix;
        let emb_pref = format!("{wp}embed_tokens.weight");
        let emb_name = src
            .first_existing(&[
                "token_embd.weight",
                &emb_pref,
                "model.embed_tokens.weight",
                "embed_tokens.weight",
                "tok_embeddings.weight",
            ])
            .ok_or_else(|| anyhow::anyhow!("missing token embedding weight"))?;
        let mut free_vram_emb: usize = 0;
        let mut total_vram_emb: usize = 0;
        let tight_vram_moe = auto_ssd
            || (src.is_gguf()
                && cfg.n_expert >= 128
                && unsafe { rad_hip::hipMemGetInfo(&mut free_vram_emb, &mut total_vram_emb) } == rad_hip::HIP_SUCCESS
                && total_vram_emb <= (18usize << 30));
        let has_sep_lm_head = src
            .first_existing(&["output.weight", "lm_head.weight", "language_model.lm_head.weight"])
            .is_some();
        let emb_is_q4_disk = match &src {
            WeightSource::Gguf(g, _, _) => g
                .tensors
                .get(emb_name)
                .map(|t| matches!(t.ggml_type, 2 | 3 | 12 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23))
                .unwrap_or(false),
            _ => false,
        };
        let tight_vram_dense_emb = has_sep_lm_head
            && cfg.n_expert == 0
            && prefer_q4
            && emb_is_q4_disk
            && total_b > 0
            && total_b <= (36usize << 30);
        let emb_fmt = if (tight_vram_moe && prefer_q4 && raw_iq_ok) || auto_ssd || tight_vram_dense_emb {
            LinearFormat::Q4_0
        } else {
            LinearFormat::Q8_0
        };
        let (tok_embd, tok_embd_fmt, host_embd) = if auto_ssd && has_sep_lm_head && cfg.n_expert >= 64 {
            if let WeightSource::Gguf(ref g, _, _) = src {
                let he = HostEmbedTable::open_gguf(g, emb_name, cfg.embd_scale)?;
                eprintln!("rad: hybrid mode streaming {emb_name} from host/SSD (0 MB VRAM)");
                (dev_alloc(16)?, 0, Some(he))
            } else {
                let emb_lin = src.load_linear_gpu(emb_name, None, emb_fmt)?;
                let f = match emb_lin.fmt {
                    LinearFormat::Q1_0 => 41,
                    LinearFormat::Q2_0 => 42,
                    LinearFormat::Q4_0 => 2,
                    LinearFormat::Q8_0 => 8,
                    LinearFormat::Exl3I8(_) => 43,
                    LinearFormat::Bf16 => 30,
                    LinearFormat::F32 => 0,
                    LinearFormat::TtResident(_) => 0,
                };
                (emb_lin.into_weights(), f, None)
            }
        } else {
            let emb_lin = src.load_linear_gpu(emb_name, None, emb_fmt)?;
            let f = match emb_lin.fmt {
                LinearFormat::Q1_0 => 41,
                LinearFormat::Q2_0 => 42,
                LinearFormat::Q4_0 => 2,
                LinearFormat::Q8_0 => 8,
                LinearFormat::Exl3I8(_) => 43,
                LinearFormat::Bf16 => 30,
                LinearFormat::F32 => 0,
                LinearFormat::TtResident(_) => 0,
            };
            (emb_lin.into_weights(), f, None)
        };
        let embed_norm_ones = if cfg.embed_rms_norm {
            Some(crate::weights::upload_f32(&vec![1.0f32; cfg.n_embd])?)
        } else {
            None
        };
        let out_norm = if load_lm_head {
            src.load_f32_dev_first(&[
                "output_norm.weight",
                &format!("{wp}norm.weight"),
                "model.norm.weight",
                "norm.weight",
            ])
            .or_else(|_| crate::weights::upload_f32(&vec![1.0f32; cfg.n_embd]))?
        } else {
            crate::weights::upload_f32(&vec![1.0f32; cfg.n_embd])?
        };
        let lm_head = if load_lm_head {
            if let Some(hn) = src.first_existing(&[
                "output.weight",
                "lm_head.weight",
                "language_model.lm_head.weight",
            ]) {
                let lm_fmt = if auto_ssd || (tight_vram_moe && prefer_q4) { emb_fmt } else { LinearFormat::Q8_0 };
                Some(src.load_linear_gpu_scaled(hn, None, lm_fmt, cfg.logit_scale)?)
            } else {
                None
            }
        } else {
            None
        };

        let is_gguf = src.is_gguf();
        let (hadamard, hdmd_weights, hdmd_inv_weights) = gdn::load_hadamard(&src, &cfg)?;
        let inv_embd = hadamard.is_some() && hdmd_inv_weights.contains(emb_name);
        let rot_lm_head = hadamard.is_some()
            && (hdmd_weights.contains("output.weight") || (lm_head.is_none() && hdmd_weights.contains("token_embd.weight")));

        let dsv41_comp_slots = if is_gguf && dsv41::has_dsv41_attn_tensors(&src, 0) {
            dsv41::load_dsv41_comp_slots(&src, &cfg, max_ctx, max_batch, lin_fmt)?
        } else {
            Vec::new()
        };

        let lp = &cfg.layer_prefix;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let is_moe = cfg.is_moe_layer(i);
            let layer = if is_gguf {
                let p = format!("blk.{i}");
                let ffn = if is_moe && src.has_tensor(&format!("{p}.ffn_gate_exps.weight")) {
                    if q4hc::can_use_stacked_moe(&cfg, true, lin_fmt) {
                        StdFfn::MoeStacked(q4hc::load_stacked_moe_gguf_ext(&src, i, lin_fmt, auto_ssd)?)
                    } else {
                        StdFfn::Moe(load_moe_ffn(&src, &cfg, i, true, lin_fmt)?)
                    }
                } else {
                    let gn = format!("{p}.ffn_gate.weight");
                    let un = format!("{p}.ffn_up.weight");
                    let dn = format!("{p}.ffn_down.weight");
                    let rot_in = hadamard.is_some() && hdmd_weights.contains(&gn);
                    let rot_down = hadamard.is_some() && hdmd_weights.contains(&dn);
                    StdFfn::Dense(DenseMlp {
                        w_gate: src.load_linear_gpu(&gn, None, lin_fmt)?,
                        w_up: src.load_linear_gpu(&un, None, lin_fmt)?,
                        w_down: src.load_linear_gpu(&dn, None, lin_fmt)?,
                        rot_in,
                        rot_down,
                    })
                };
                let attn = if dsv41::has_dsv41_attn_tensors(&src, i) {
                    StdAttn::Dsv41(dsv41::load_dsv41_attn(&src, &cfg, i, max_batch, lin_fmt, &dsv41_comp_slots)?)
                } else if src.has_tensor(&format!("{p}.shortconv.in_proj.weight")) {
                    let l_cache = cfg.conv_l_cache.max(3);
                    let in_n = format!("{p}.shortconv.in_proj.weight");
                    let out_n = format!("{p}.shortconv.out_proj.weight");
                    StdAttn::ShortConv(ShortConvBlock {
                        in_proj: src.load_linear_gpu(&in_n, None, lin_fmt)?,
                        conv_w: src.load_f32_dev(&format!("{p}.shortconv.conv.weight"))?,
                        out_proj: src.load_linear_gpu(&out_n, None, lin_fmt)?,
                        l_cache,
                        rot_in: hadamard.is_some() && hdmd_weights.contains(&in_n),
                        rot_o: hadamard.is_some() && hdmd_weights.contains(&out_n),
                    })
                } else if src.has_tensor(&format!("{p}.ssm_conv1d.weight")) {
                    StdAttn::Gdn(gdn::load_gdn_gguf(&src, &cfg, &p, lin_fmt, hadamard.is_some(), &hdmd_weights)?)
                } else if mla::has_mla_tensors(&src, &cfg, i, true) {
                    StdAttn::Mla(mla::load_mla_attn(&src, &cfg, i, true, lin_fmt)?)
                } else {
                    let qn = format!("{p}.attn_q.weight");
                    let on = format!("{p}.attn_output.weight");
                    let attn_gate = if src.has_tensor(&format!("{p}.attn_gate.weight")) {
                        let ag_n = format!("{p}.attn_gate.weight");
                        let ag_out = src.tensor_shape(&ag_n).ok().and_then(|s| s.first().copied()).unwrap_or(0);
                        let ag_fmt = if ag_out > cfg.n_head { lin_fmt } else { LinearFormat::F32 };
                        Some(src.load_linear_gpu(&ag_n, None, ag_fmt)?)
                    } else {
                        None
                    };
                    let wq = src.load_linear_gpu(&qn, Some(&format!("{p}.attn_q.bias")), lin_fmt)?;
                    let q_has_gate = wq.n_out == cfg.n_head * cfg.head_dim * 2;
                    StdAttn::Gqa(GqaAttn {
                        wq,
                        wk: src.load_linear_gpu(&format!("{p}.attn_k.weight"), Some(&format!("{p}.attn_k.bias")), lin_fmt)?,
                        wv: src.load_linear_gpu(&format!("{p}.attn_v.weight"), Some(&format!("{p}.attn_v.bias")), lin_fmt)?,
                        wo: src.load_linear_gpu(&on, Some(&format!("{p}.attn_output.bias")), lin_fmt)?,
                        attn_gate,
                        q_has_gate,
                        rot_in: hadamard.is_some() && hdmd_weights.contains(&qn),
                        rot_o: hadamard.is_some() && hdmd_weights.contains(&on),
                    })
                };
                let (post_attn_norm, ffn_norm) = if src.has_tensor(&format!("{p}.ffn_norm.weight")) {
                    (
                        if src.has_tensor(&format!("{p}.post_attention_norm.weight")) {
                            Some(src.load_f32_dev(&format!("{p}.post_attention_norm.weight"))?)
                        } else {
                            None
                        },
                        src.load_f32_dev(&format!("{p}.ffn_norm.weight"))?,
                    )
                } else if src.has_tensor(&format!("{p}.post_attention_norm.weight")) {
                    (None, src.load_f32_dev(&format!("{p}.post_attention_norm.weight"))?)
                } else {
                    (None, crate::weights::upload_f32(&vec![1.0f32; cfg.n_embd])?)
                };
                let attn_norm = if src.has_tensor(&format!("{p}.attn_norm.weight")) {
                    src.load_f32_dev(&format!("{p}.attn_norm.weight"))?
                } else {
                    crate::weights::upload_f32(&vec![1.0f32; cfg.n_embd])?
                };
                StdLayer {
                    attn_norm,
                    attn,
                    q_norm: if src.has_tensor(&format!("{p}.attn_q_norm.weight")) {
                        Some(src.load_f32_dev(&format!("{p}.attn_q_norm.weight"))?)
                    } else {
                        None
                    },
                    k_norm: if src.has_tensor(&format!("{p}.attn_k_norm.weight")) {
                        Some(src.load_f32_dev(&format!("{p}.attn_k_norm.weight"))?)
                    } else {
                        None
                    },
                    post_attn_norm,
                    ffn_norm,
                    post_ffn_norm: if src.has_tensor(&format!("{p}.post_ffw_norm.weight")) {
                        Some(src.load_f32_dev(&format!("{p}.post_ffw_norm.weight"))?)
                    } else {
                        None
                    },
                    ffn,
                }
            } else {
                let p = format!("{lp}{i}");
                let is_hc_layer = src.has_tensor(&format!("{p}.attn_hyper_connection.hc_norm.weight"));
                let has_pre_ff = src.has_tensor(&format!("{p}.pre_feedforward_layernorm.weight"));
                let has_op_norm = src.has_tensor(&format!("{p}.operator_norm.weight")) || src.has_tensor(&format!("{p}.attention_norm.weight"));
                let load_hf_norm = |name: &str| -> Result<DevBuf> {
                    if cfg.arch == crate::arch::config::ArchKind::MuseGlimmer {
                        let mut v = src.load_f32(name)?;
                        for x in &mut v {
                            *x += 1.0;
                        }
                        crate::weights::upload_f32(&v)
                    } else {
                        src.load_f32_dev(name)
                    }
                };
                let (post_attn_norm, ffn_norm) = if is_hc_layer {
                    (None, crate::weights::upload_f32(&vec![1.0f32; cfg.n_embd])?)
                } else if has_op_norm {
                    (
                        if src.has_tensor(&format!("{p}.post_operator_norm.weight")) {
                            Some(load_hf_norm(&format!("{p}.post_operator_norm.weight"))?)
                        } else {
                            None
                        },
                        load_hf_norm(&format!("{p}.ffn_norm.weight"))?,
                    )
                } else if has_pre_ff {
                    (
                        Some(load_hf_norm(&format!("{p}.post_attention_layernorm.weight"))?),
                        load_hf_norm(&format!("{p}.pre_feedforward_layernorm.weight"))?,
                    )
                } else {
                    (None, load_hf_norm(&format!("{p}.post_attention_layernorm.weight"))?)
                };
                let post_ffn_norm = if src.has_tensor(&format!("{p}.post_feedforward_layernorm.weight")) {
                    Some(load_hf_norm(&format!("{p}.post_feedforward_layernorm.weight"))?)
                } else if src.has_tensor(&format!("{p}.post_ffn_norm.weight")) {
                    Some(load_hf_norm(&format!("{p}.post_ffn_norm.weight"))?)
                } else {
                    None
                };
                let mid_l = if nv_dq4 == 7 { i >= 8 && i + 8 < cfg.n_layer } else if nv_dq4 == 6 { i >= 6 && i + 6 < cfg.n_layer } else { i >= 4 && i + 4 < cfg.n_layer };
                let sh_f = if nv_dq4 == 2 || nv_dq4 == 3 || ((nv_dq4 == 5 || nv_dq4 == 6) && mid_l) { LinearFormat::Q4_0 } else { lin_fmt };
                let ffn = if is_moe && q4hc::has_stacked_moe_hf(&src, &cfg, &p, i) {
                    StdFfn::MoeStacked(q4hc::load_stacked_moe_hf(&src, &cfg, &p, i, sh_f)?)
                } else if is_moe
                    && (src.has_tensor(&format!("{p}.mlp.gate.weight"))
                        || src.has_tensor(&format!("{p}.block_sparse_moe.gate.weight"))
                        || src.has_tensor(&format!("{p}.feed_forward.router.weight"))
                        || src.has_tensor(&format!("{p}.feed_forward.gate.weight"))
                        || src.has_tensor(&format!("{p}.ffn.gate.weight"))
                        || src.has_tensor(&format!("{p}.ffn.router.weight")))
                {
                    StdFfn::Moe(load_moe_ffn(&src, &cfg, i, false, lin_fmt)?)
                } else {
                    let w_gate = src.load_linear_first_of(
                        &[
                            &format!("{p}.mlp.gate_proj.weight"),
                            &format!("{p}.feed_forward.w1.weight"),
                            &format!("{p}.ffn.ffn.w1.weight"),
                            &format!("{p}.ffn.w1.weight"),
                        ],
                        &[],
                        lin_fmt,
                    )?;
                    let w_up = if cfg.act_kind == ActKind::SquaredReluClamped
                        && src
                            .first_existing(&[
                                &format!("{p}.mlp.up_proj.weight"),
                                &format!("{p}.feed_forward.w3.weight"),
                                &format!("{p}.ffn.ffn.w3.weight"),
                            ])
                            .is_none()
                    {
                        GpuLinear {
                            w: dev_alloc(16)?,
                            bias: None,
                            fmt: LinearFormat::F32,
                            n_out: w_gate.n_out,
                            n_in: w_gate.n_in,
                            lora: Vec::new(),
                        }
                    } else {
                        src.load_linear_first_of(
                            &[
                                &format!("{p}.mlp.up_proj.weight"),
                                &format!("{p}.feed_forward.w3.weight"),
                                &format!("{p}.ffn.ffn.w3.weight"),
                            ],
                            &[],
                            lin_fmt,
                        )?
                    };
                    let w_down = src.load_linear_first_of(
                        &[
                            &format!("{p}.mlp.down_proj.weight"),
                            &format!("{p}.feed_forward.w2.weight"),
                            &format!("{p}.ffn.ffn.w2.weight"),
                            &format!("{p}.ffn.w2.weight"),
                        ],
                        &[],
                        lin_fmt,
                    )?;
                    StdFfn::Dense(DenseMlp {
                        w_gate,
                        w_up,
                        w_down,
                        rot_in: false,
                        rot_down: false,
                    })
                };
                let attn = if src.has_tensor(&format!("{p}.conv.in_proj.weight")) {
                    let l_cache = cfg.conv_l_cache.max(3);
                    StdAttn::ShortConv(ShortConvBlock {
                        in_proj: src.load_linear_gpu(&format!("{p}.conv.in_proj.weight"), None, lin_fmt)?,
                        conv_w: src.load_f32_dev(&format!("{p}.conv.conv.weight"))?,
                        out_proj: src.load_linear_gpu(&format!("{p}.conv.out_proj.weight"), None, lin_fmt)?,
                        l_cache,
                        rot_in: false,
                        rot_o: false,
                    })
                } else if src.has_tensor(&format!("{p}.linear_attn.in_proj_qkv.weight")) {
                    let gdn_f = if (nv_dq4 >= 1 && nv_dq4 <= 3) || (nv_dq4 >= 4 && nv_dq4 <= 8 && mid_l) { LinearFormat::Q4_0 } else { lin_fmt };
                    let gdn_wo_f = if nv_dq4 == 8 { lin_fmt } else { gdn_f };
                    StdAttn::Gdn(gdn::load_gdn_hf(&src, &cfg, &p, gdn_f, gdn_wo_f)?)
                } else if mla::has_mla_tensors(&src, &cfg, i, false) {
                    StdAttn::Mla(mla::load_mla_attn(&src, &cfg, i, false, lin_fmt)?)
                } else {
                    let attn_gate = if src.has_tensor(&format!("{p}.self_attn.gate_proj.weight")) {
                        let ag_n = format!("{p}.self_attn.gate_proj.weight");
                        let ag_out = src.tensor_shape(&ag_n).ok().and_then(|s| s.first().copied()).unwrap_or(0);
                        let ag_fmt = if ag_out > cfg.n_head { gqa_fmt } else { LinearFormat::F32 };
                        Some(src.load_linear_gpu(&ag_n, None, ag_fmt)?)
                    } else {
                        None
                    };
                    let wq = src.load_linear_first_of(
                        &[&format!("{p}.self_attn.q_proj.weight"), &format!("{p}.attention.wq.weight")],
                        &[&format!("{p}.self_attn.q_proj.bias")],
                        gqa_fmt,
                    )?;
                    let q_has_gate = wq.n_out == cfg.n_head * cfg.head_dim * 2;
                    StdAttn::Gqa(GqaAttn {
                        wq,
                        wk: src.load_linear_first_of(
                            &[&format!("{p}.self_attn.k_proj.weight"), &format!("{p}.attention.wk.weight")],
                            &[&format!("{p}.self_attn.k_proj.bias")],
                            gqa_fmt,
                        )?,
                        wv: src.load_linear_first_of(
                            &[&format!("{p}.self_attn.v_proj.weight"), &format!("{p}.attention.wv.weight")],
                            &[&format!("{p}.self_attn.v_proj.bias")],
                            gqa_fmt,
                        )?,
                        wo: src.load_linear_first_of(
                            &[&format!("{p}.self_attn.o_proj.weight"), &format!("{p}.attention.wo.weight")],
                            &[&format!("{p}.self_attn.o_proj.bias")],
                            gqa_fmt,
                        )?,
                        attn_gate,
                        q_has_gate,
                        rot_in: false,
                        rot_o: false,
                    })
                };
                StdLayer {
                    attn_norm: if is_hc_layer {
                        crate::weights::upload_f32(&vec![1.0f32; cfg.n_embd])?
                    } else if cfg.arch == crate::arch::config::ArchKind::MuseGlimmer {
                        load_hf_norm(&format!("{p}.input_layernorm.weight"))?
                    } else {
                        src.load_f32_dev_first(&[
                            &format!("{p}.input_layernorm.weight"),
                            &format!("{p}.operator_norm.weight"),
                            &format!("{p}.attention_norm.weight"),
                        ])?
                    },
                    attn,
                    q_norm: if src.has_tensor(&format!("{p}.self_attn.q_norm.weight")) {
                        Some(src.load_f32_dev(&format!("{p}.self_attn.q_norm.weight"))?)
                    } else if cfg.arch == crate::arch::config::ArchKind::MuseGlimmer {
                        Some(crate::weights::upload_f32(&vec![cfg.qk_scale_factor; cfg.head_dim])?)
                    } else {
                        None
                    },
                    k_norm: if src.has_tensor(&format!("{p}.self_attn.k_norm.weight")) {
                        Some(src.load_f32_dev(&format!("{p}.self_attn.k_norm.weight"))?)
                    } else if cfg.arch == crate::arch::config::ArchKind::MuseGlimmer {
                        Some(crate::weights::upload_f32(&vec![1.0f32; cfg.head_dim])?)
                    } else {
                        None
                    },
                    post_attn_norm,
                    ffn_norm,
                    post_ffn_norm,
                    ffn,
                }
            };
            layers.push(layer);
        }

        let kv_tq_bits = Self::detect_kv_tq_bits(cfg.head_dim, load_lm_head);
        let (k_bytes, v_bytes) = Self::kv_layer_bytes(max_ctx, cfg.n_head_kv, cfg.head_dim, kv_tq_bits);
        let mut kv = Vec::with_capacity(cfg.n_layer);
        let mut conv_states: Vec<Option<DevBuf>> = Vec::with_capacity(cfg.n_layer);
        let mut gdn_ssm_states: Vec<Option<DevBuf>> = Vec::with_capacity(cfg.n_layer);
        let mut has_shortconv = false;
        let mut has_gdn = false;
        let mut gdn_conv_dim = 0usize;
        let mut gdn_v_dim = 0usize;
        let mut gdn_v_heads = 0usize;
        let mut max_attn_gate_out = 0usize;
        let mut has_q_gate = false;
        for layer in &layers {
            match &layer.attn {
                StdAttn::ShortConv(sc) => {
                    has_shortconv = true;
                    let slen = sc.l_cache.saturating_sub(1).max(1);
                    let st_bytes = cfg.n_embd * slen * 4;
                    let mut st_buf = dev_alloc(st_bytes)?;
                    let zeros = vec![0u8; st_bytes];
                    dev_copy_from(&mut st_buf, &zeros, None)?;
                    conv_states.push(Some(st_buf));
                    gdn_ssm_states.push(None);
                }
                StdAttn::Gdn(gdn) => {
                    has_gdn = true;
                    let cdim = gdn.n_k_heads * gdn.head_dim * 2 + gdn.n_v_heads * gdn.head_dim;
                    gdn_conv_dim = gdn_conv_dim.max(cdim);
                    gdn_v_dim = gdn_v_dim.max(gdn.n_v_heads * gdn.head_dim);
                    gdn_v_heads = gdn_v_heads.max(gdn.n_v_heads);
                    let c_bytes = cdim * gdn.d_conv.saturating_sub(1).max(1) * 4;
                    let mut c_buf = dev_alloc(c_bytes)?;
                    dev_copy_from(&mut c_buf, &vec![0u8; c_bytes], None)?;
                    conv_states.push(Some(c_buf));
                    let gdn_f16 = gdn.head_dim == 128 && std::env::var("RAD_GDN_STATE_F16").map(|v| v != "0").unwrap_or(true);
                    let s_bytes = gdn.n_v_heads * gdn.head_dim * gdn.head_dim * if gdn_f16 { 2 } else { 4 };
                    let mut s_buf = dev_alloc(s_bytes)?;
                    dev_copy_from(&mut s_buf, &vec![0u8; s_bytes], None)?;
                    gdn_ssm_states.push(Some(s_buf));
                }
                StdAttn::Gqa(g) => {
                    if let Some(ref ag) = g.attn_gate {
                        max_attn_gate_out = max_attn_gate_out.max(ag.n_out);
                    }
                    if g.q_has_gate {
                        has_q_gate = true;
                    }
                    conv_states.push(None);
                    gdn_ssm_states.push(None);
                }
                StdAttn::Mla(_) | StdAttn::Dsv41(_) => {
                    conv_states.push(None);
                    gdn_ssm_states.push(None);
                }
            }
        }
        let swa_ring = Self::swa_ring_cap_for(cfg.swa_window, max_batch);
        let (swa_k_bytes, swa_v_bytes) = if swa_ring > 0 && swa_ring < max_ctx {
            Self::kv_layer_bytes(swa_ring, cfg.n_head_kv, cfg.head_dim, kv_tq_bits)
        } else {
            (k_bytes, v_bytes)
        };
        let mut n_swa_ring_layers = 0usize;
        if load_lm_head {
            for (li, layer) in layers.iter().enumerate() {
                if matches!(layer.attn, StdAttn::ShortConv(_) | StdAttn::Gdn(_) | StdAttn::Dsv41(_)) {
                    kv.push(StdKvLayer {
                        k: dev_alloc(16)?,
                        v: dev_alloc(16)?,
                    });
                } else {
                    let is_swa = cfg.layer_is_swa.get(li).copied().unwrap_or(false);
                    if is_swa && swa_ring > 0 && swa_ring < max_ctx {
                        let k = dev_alloc(swa_k_bytes)?;
                        let v = dev_alloc(swa_v_bytes)?;
                        Self::register_kv_ring(k.ptr, v.ptr, swa_ring);
                        n_swa_ring_layers += 1;
                        kv.push(StdKvLayer { k, v });
                    } else {
                        kv.push(StdKvLayer {
                            k: dev_alloc(k_bytes)?,
                            v: dev_alloc(v_bytes)?,
                        });
                    }
                }
            }
            if n_swa_ring_layers > 0 {
                eprintln!(
                    "rad: swa ring kv cap={swa_ring} for {n_swa_ring_layers}/{} layers (max_ctx={max_ctx})",
                    layers.len()
                );
            }
        } else {
            kv.push(StdKvLayer {
                k: dev_alloc(k_bytes)?,
                v: dev_alloc(v_bytes)?,
            });
        }

        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let max_ff = cfg.n_ff.max(cfg.n_ff_exp).max(cfg.n_ff_shared).max(cfg.n_ff_dense);
        let max_attn_out = q_dim.max(gdn_v_dim);
        let max_q8_dim = (cfg.n_embd * cfg.hc_mult.max(1)).max(max_attn_out).max(max_ff);
        let xq_bytes = max_batch * (max_q8_dim / 32) * 40;
        let dsv41_mhc = Dsv41MhcState::try_load(&src, &cfg, dsv41_comp_slots, max_batch)?;
        let dsv41_engram = if dsv41_mhc.is_some() {
            Dsv41EngramState::try_load(&src, &cfg, lin_fmt, max_batch)?
        } else {
            None
        };
        let hc = if dsv41_mhc.is_some() { None } else { HcState::try_load(&src, &cfg, lin_fmt, max_batch)? };
        let ple = if dsv41_mhc.is_some() { None } else { PleState::try_load(&src, &cfg, lin_fmt, max_batch)? };
        let kv_map: Vec<usize> = (0..layers.len()).map(|i| if load_lm_head { i } else { 0 }).collect();
        let qsa = QsaState::try_new(&src, &cfg, is_gguf, &lp, 0, layers.len(), &kv_map, kv.len(), max_ctx, max_batch)?;
        let has_stacked_moe = layers.iter().any(|l| matches!(l.ffn, StdFfn::MoeStacked(_)));
        let stacked_moe_scratch = if has_stacked_moe {
            Some(q4hc::StackedMoeScratch::new(max_batch, cfg.n_expert_used.max(1), cfg.n_ff_exp.max(32))?)
        } else {
            None
        };
        let moe_n = cfg.n_expert.max(1);
        let gate_elems = if has_q_gate { q_dim } else { max_attn_gate_out };

        let mut stream: HipStream = std::ptr::null_mut();
        unsafe {
            let rc = rad_hip::hipStreamCreate(&mut stream);
            if rc != rad_hip::HIP_SUCCESS {
                anyhow::bail!("hipStreamCreate failed rc={rc}");
            }
        }

        let disable_graph = auto_ssd
            || dsv41_mhc.is_some()
            || host_embd.is_some()
            || ssd_stream::ssd_stream_enabled()
            || std::env::var("RAD_NO_GRAPH").ok().as_deref() == Some("1");

        #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
        let mut model = Self {
            cur: dev_alloc(max_batch * cfg.n_embd * 4)?,
            norm_buf: dev_alloc(max_batch * cfg.n_embd * 4)?,
            rot_buf: dev_alloc(if hadamard.is_some() { max_batch * max_q8_dim * 4 } else { 16 })?,
            q_buf: dev_alloc(max_batch * q_dim * 4)?,
            q_full_buf: dev_alloc(if has_q_gate { max_batch * q_dim * 2 * 4 } else { 16 })?,
            k_buf: dev_alloc(max_batch * kv_dim * 4)?,
            v_buf: dev_alloc(max_batch * kv_dim * 4)?,
            bcx_buf: dev_alloc(if has_shortconv {
                max_batch * cfg.n_embd * 3 * 4
            } else if has_gdn {
                max_batch * gdn_conv_dim * 4
            } else {
                16
            })?,
            gdn_qkv_conv_buf: dev_alloc(if has_gdn { max_batch * gdn_conv_dim * 4 } else { 16 })?,
            gdn_z_buf: dev_alloc(if has_gdn { max_batch * gdn_v_dim * 4 } else { 16 })?,
            gdn_alpha_buf: dev_alloc(if has_gdn { max_batch * gdn_v_heads * 4 } else { 16 })?,
            gdn_beta_buf: dev_alloc(if has_gdn { max_batch * gdn_v_heads * 4 } else { 16 })?,
            head_gate_buf: dev_alloc(if gate_elems > 0 { max_batch * gate_elems * 4 } else { 16 })?,
            attn_out: dev_alloc(max_batch * max_attn_out * 4)?,
            proj_out: dev_alloc(max_batch * cfg.n_embd * 4)?,
            moe_accum: dev_alloc(if cfg.n_expert > 0 { max_batch * cfg.n_embd * 4 } else { 16 })?,
            router_logits: dev_alloc(if cfg.n_expert > 0 { max_batch * moe_n * 4 } else { 16 })?,
            gate_buf: dev_alloc(max_batch * max_ff * 4)?,
            up_buf: dev_alloc(max_batch * max_ff * 4)?,
            act_buf: dev_alloc(max_batch * max_ff * 4)?,
            xq_buf: dev_alloc(xq_bytes.max(64))?,
            logits_buf: dev_alloc(if load_lm_head {
                lm_head.as_ref().map(|h| h.n_out).unwrap_or(cfg.vocab_size).max(cfg.vocab_size) * 4
            } else {
                16
            })?,
            logits_screened: false,
            decode_graph_screened: false,
            last_head_idx: 0,
            d_anchor_h: dev_alloc(cfg.n_embd * 4)?,
            anchor_tap_layers: Vec::new(),
            d_anchor_taps: None,
            d_toks: dev_alloc(max_batch * 4)?,
            d_pos: dev_alloc(max_batch * 4)?,
            d_kv_pos: dev_alloc(max_batch * 4)?,
            d_mask: dev_alloc(max_batch * 4)?,
            d_arg: dev_alloc(4)?,
            cfg,
            max_ctx,
            pos: 0,
            kv_tq_bits,
            layer_offset: 0,
            has_lm_head: load_lm_head,
            ar_host_buf: Vec::new(),
            tok_embd,
            tok_embd_fmt,
            embed_norm_ones,
            out_norm,
            lm_head,
            hadamard,
            hc,
            ple,
            qsa,
            dsv41_mhc,
            dsv41_engram,
            host_embd,
            inv_embd,
            rot_lm_head,
            layers,
            kv,
            conv_states,
            gdn_ssm_states,
            max_batch,
            stream,
            decode_graph: None,
            graph_state: if disable_graph { 3 } else { 0 },
            graph_capturing: false,
            #[cfg(target_os = "macos")]
            ane_prewarmed: false,
            multi: None,
            tree_state: None,
            stacked_moe_scratch,
            looped: None,
            prefill_cap: None,
            tp_world: 1,
            tp_ar: std::sync::Mutex::new(None),
            pending_embed_patches: Vec::new(),
            skip_last_layer_tail: 0,
            seq0_clean: true,
            tt_qwen4: None,
            ple_prev_toks: Vec::new(),
            tt_last_tree_tokens: Vec::new(),
            tt_last_pos0: 0,
        };
        let ssd_layers: Vec<&ssd_stream::SsdMoeLayer> = model
            .layers
            .iter()
            .filter_map(|l| match &l.ffn {
                StdFfn::MoeStacked(m) => m.ssd_stream.as_ref(),
                _ => None,
            })
            .collect();
        if !ssd_layers.is_empty() {
            let vram_budget = ssd_stream::compute_post_load_vram_budget(vram_before_load);
            ssd_stream::finalize_ssd_moe_layers(&ssd_layers, vram_budget)?;
        }
        #[cfg(target_os = "macos")]
        model.prepack_q2_weights();
        model.prewarm_q2u_lm_head();
        #[cfg(target_os = "macos")]
        model.init_qwen4_l0_table();
        let n_lay = model.layers.len();
        if n_lay >= 32 {
            let nv3_edge = std::env::var("RAD_NVFP3_EDGE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(2);
            let hc_edge = std::env::var("RAD_HC_NVFP4_EDGE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(4);
            let gqa_nv4 = std::env::var("RAD_NVFP4_GQA").map(|v| v == "1").unwrap_or(false);
            let dense_nv4_edge = std::env::var("RAD_NVFP4_DENSE_EDGE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(8);
            let dense_in_edge = std::env::var("RAD_NVFP4_IN_EDGE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(dense_nv4_edge);
            let gqa_nv4_edge = std::env::var("RAD_NVFP4_GQA_EDGE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(8);
            let hc_wd_nv4 = std::env::var("RAD_HC_WD_NVFP4").map(|v| v == "1").unwrap_or(false);
            let hc_wd_edge = std::env::var("RAD_HC_WD_EDGE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(6);
            for (li, lay) in model.layers.iter().enumerate() {
                if hc_wd_nv4 && li >= hc_wd_edge && li + hc_wd_edge < n_lay {
                    if let Some(ref hc_s) = model.hc {
                        unsafe {
                            if hc_s.layers[li].attn.down.fmt == LinearFormat::Q8_0 { ops_ext::rad_llm_nvfp4_allow_w(hc_s.layers[li].attn.down.w.ptr); }
                            if hc_s.layers[li].ffn.down.fmt == LinearFormat::Q8_0 { ops_ext::rad_llm_nvfp4_allow_w(hc_s.layers[li].ffn.down.w.ptr); }
                        }
                    }
                }
                if li >= nv3_edge && li + nv3_edge < n_lay {
                    if let StdFfn::MoeStacked(ref moe) = lay.ffn {
                        if moe.w_gate_s2.is_some() {
                            unsafe {
                                ops_ext::rad_llm_nvfp3_allow_w(moe.w_gate_exps.ptr);
                                ops_ext::rad_llm_nvfp3_allow_w(moe.w_up_exps.ptr);
                                ops_ext::rad_llm_nvfp3_allow_w(moe.w_down_exps.ptr);
                            }
                        }
                    }
                }
                if li >= hc_edge && li + hc_edge < n_lay {
                    if let Some(ref hc_s) = model.hc {
                        unsafe {
                            ops_ext::rad_llm_nvfp3_allow_w(hc_s.layers[li].attn.down.w.ptr);
                            ops_ext::rad_llm_nvfp3_allow_w(hc_s.layers[li].attn.up.w.ptr);
                            ops_ext::rad_llm_nvfp3_allow_w(hc_s.layers[li].ffn.down.w.ptr);
                            ops_ext::rad_llm_nvfp3_allow_w(hc_s.layers[li].ffn.up.w.ptr);
                        }
                    }
                    if let StdFfn::MoeStacked(ref moe) = lay.ffn {
                        if let Some(ref sh) = moe.shared {
                            unsafe {
                                ops_ext::rad_llm_nvfp3_allow_w(sh.w_gate.w.ptr);
                                ops_ext::rad_llm_nvfp3_allow_w(sh.w_up.w.ptr);
                            }
                        }
                    }
                }
                if li >= dense_in_edge && li + dense_in_edge < n_lay {
                    if let StdAttn::Gdn(ref gdn) = lay.attn {
                        unsafe {
                            if gdn.wqkv.fmt == LinearFormat::Q8_0 { ops_ext::rad_llm_nvfp4_allow_w(gdn.wqkv.w.ptr); }
                            if gdn.wgate.fmt == LinearFormat::Q8_0 { ops_ext::rad_llm_nvfp4_allow_w(gdn.wgate.w.ptr); }
                        }
                    }
                    if let StdFfn::MoeStacked(ref moe) = lay.ffn {
                        if let Some(ref sh) = moe.shared {
                            unsafe {
                                if sh.w_gate.fmt == LinearFormat::Q8_0 { ops_ext::rad_llm_nvfp4_allow_w(sh.w_gate.w.ptr); }
                                if sh.w_up.fmt == LinearFormat::Q8_0 { ops_ext::rad_llm_nvfp4_allow_w(sh.w_up.w.ptr); }
                                if sh.w_down.fmt == LinearFormat::Q8_0 { ops_ext::rad_llm_nvfp4_allow_w(sh.w_down.w.ptr); }
                            }
                        }
                    }
                }
                if li >= dense_nv4_edge && li + dense_nv4_edge < n_lay {
                    if let StdAttn::Gdn(ref gdn) = lay.attn {
                        unsafe {
                            if gdn.wo.fmt == LinearFormat::Q8_0 { ops_ext::rad_llm_nvfp4_allow_w(gdn.wo.w.ptr); }
                        }
                    }
                }
                if gqa_nv4 && li >= gqa_nv4_edge && li + gqa_nv4_edge < n_lay {
                    if let StdAttn::Gqa(ref gqa) = lay.attn {
                        unsafe {
                            if gqa.wq.fmt == LinearFormat::Q8_0 { ops_ext::rad_llm_nvfp4_allow_w(gqa.wq.w.ptr); }
                            if gqa.wk.fmt == LinearFormat::Q8_0 { ops_ext::rad_llm_nvfp4_allow_w(gqa.wk.w.ptr); }
                            if gqa.wv.fmt == LinearFormat::Q8_0 { ops_ext::rad_llm_nvfp4_allow_w(gqa.wv.w.ptr); }
                            if gqa.wo.fmt == LinearFormat::Q8_0 { ops_ext::rad_llm_nvfp4_allow_w(gqa.wo.w.ptr); }
                        }
                    }
                }
            }
        }
        Ok(model)
    }

    #[cfg(target_os = "macos")]
    fn init_qwen4_l0_table(&mut self) {
        if !std::env::var("RAD_L0_TABLE").map(|v| v == "1").unwrap_or(false) {
            return;
        }
        if self.layer_offset != 0 || self.inv_embd || self.embed_norm_ones.is_some() || self.layers.is_empty() || self.hc.is_none() || self.dsv41_mhc.is_some() {
            return;
        }
        if self.ple.as_ref().map_or(false, |p| p.layer_slot_idx(0).is_some()) {
            return;
        }
        let gdn = match &self.layers[0].attn {
            StdAttn::Gdn(g) if !g.rot_in && g.wqkv.fmt == LinearFormat::Q4_0 && g.wgate.fmt == LinearFormat::Q4_0 && g.walpha.fmt == LinearFormat::F32 && g.wbeta.fmt == LinearFormat::F32 && g.wqkv.bias.is_none() && g.wgate.bias.is_none() && g.walpha.bias.is_none() && g.wbeta.bias.is_none() => g,
            _ => return,
        };
        let hc = self.hc.as_ref().unwrap();
        let default_v = 32768usize;
        let l0_vocab = std::env::var("RAD_L0_TABLE_VOCAB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(default_v)
            .min(self.cfg.vocab_size);
        if l0_vocab < 256 {
            return;
        }
        let n_qkv = gdn.wqkv.n_out;
        let n_z = gdn.wgate.n_out;
        let n_a = gdn.walpha.n_out;
        let n_b = gdn.wbeta.n_out;
        let hc_mult = hc.hc_mult;
        let stride = n_qkv + n_z + n_a + n_b + hc_mult;
        let bytes = l0_vocab * stride * 2;
        let tbl = match dev_alloc(bytes) {
            Ok(b) => b,
            Err(_) => return,
        };
        let s = self.stream;
        let chunk = self.max_batch.min(64).max(1);
        let mut h_toks = vec![0i32; chunk];
        let mut off = 0usize;
        while off < l0_vocab {
            let cb = (l0_vocab - off).min(chunk);
            for i in 0..cb {
                h_toks[i] = (off + i) as i32;
            }
            if unsafe {
                rad_hip::hipMemcpyAsync(
                    self.d_toks.ptr,
                    h_toks.as_ptr() as *const core::ffi::c_void,
                    cb * 4,
                    rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                    s,
                )
            } != rad_hip::HIP_SUCCESS
            {
                return;
            }
            if self.embed_tokens_into_dev(self.d_toks.ptr as *const i32, self.cur.ptr as *mut f32, cb).is_err() {
                return;
            }
            let hc = self.hc.as_ref().unwrap();
            if hc.init_from_embd(s, &self.cur, cb).is_err() {
                return;
            }
            if hc.pre_sublayer(s, 0, false, &self.norm_buf, self.xq_buf.ptr, cb, self.cfg.rms_eps, self.cfg.norm_weight_offset, true).is_err() {
                return;
            }
            let gdn = match &self.layers[0].attn { StdAttn::Gdn(g) => g, _ => return };
            let rc = unsafe {
                q4hc::rad_mtl_gdn_in4_q4_f16(
                    s,
                    gdn.wqkv.w.ptr as *const u8,
                    gdn.wgate.w.ptr as *const u8,
                    gdn.walpha.w.ptr as *const f32,
                    gdn.wbeta.w.ptr as *const f32,
                    self.xq_buf.ptr,
                    self.norm_buf.ptr as *const f32,
                    self.bcx_buf.ptr as *mut f32,
                    self.gdn_z_buf.ptr as *mut f32,
                    self.gdn_alpha_buf.ptr as *mut f32,
                    self.gdn_beta_buf.ptr as *mut f32,
                    n_qkv as i32,
                    n_z as i32,
                    n_a as i32,
                    n_b as i32,
                    gdn.wqkv.n_in as i32,
                    cb as i32,
                )
            };
            if rc != 0 {
                return;
            }
            unsafe {
                q4hc::rad_mtl_qwen4_l0_pack_f16(
                    s,
                    self.bcx_buf.ptr as *const f32,
                    self.gdn_z_buf.ptr as *const f32,
                    self.gdn_alpha_buf.ptr as *const f32,
                    self.gdn_beta_buf.ptr as *const f32,
                    hc.inject_g_buf.ptr as *const f32,
                    tbl.ptr,
                    n_qkv as i32,
                    n_z as i32,
                    n_a as i32,
                    n_b as i32,
                    hc_mult as i32,
                    off as i32,
                    cb as i32,
                );
            }
            off += cb;
        }
        unsafe { rad_hip::hipStreamSynchronize(s); }
        if let Some(ref mut hc) = self.hc {
            hc.l0_table = Some((tbl, l0_vocab));
        }
    }

    pub(super) fn mark_slot_dirty(&mut self, seq: usize) {
        if seq == 0 {
            self.seq0_clean = false;
        } else if let Some(ref mut m) = self.multi {
            if let Some(slot) = m.extra.get_mut(seq - 1) {
                slot.clean = false;
            }
        }
    }

    pub fn reset(&mut self) {
        if let Some(tt) = self.tt_muse() {
            let _ = tt.reset_seq(0);
            self.pos = 0;
            self.seq0_clean = true;
            return;
        }
        if let Some(ref tt) = self.tt_qwen4 {
            let _ = tt.reset_seq(0);
            self.tt_reset_ple_prev(0);
            self.pos = 0;
            self.seq0_clean = true;
            return;
        }
        self.flush_pending_multi_gdn_commit();
        self.pos = 0;
        let s = self.stream;
        if !self.seq0_clean {
            for (li, st) in self.conv_states.iter_mut().enumerate() {
                match (st.as_mut(), &self.layers[li].attn) {
                    (Some(buf), StdAttn::ShortConv(sc)) => {
                        let n = (sc.out_proj.n_in * sc.l_cache.saturating_sub(1).max(1)) as i32;
                        unsafe { ops::rad_zero_f32(s, buf.ptr as *mut f32, n) };
                    }
                    (Some(buf), StdAttn::Gdn(gdn)) => {
                        let cdim = gdn.n_k_heads * gdn.head_dim * 2 + gdn.n_v_heads * gdn.head_dim;
                        let n = (cdim * gdn.d_conv.saturating_sub(1).max(1)) as i32;
                        unsafe { ops::rad_zero_f32(s, buf.ptr as *mut f32, n) };
                    }
                    _ => {}
                }
                if let (Some(sbuf), StdAttn::Gdn(_)) = (self.gdn_ssm_states[li].as_mut(), &self.layers[li].attn) {
                    let n = (sbuf.len / 4) as i32;
                    unsafe { ops::rad_zero_f32(s, sbuf.ptr as *mut f32, n) };
                }
            }
            self.seq0_clean = true;
        }
        if let Some(ref mut ple) = self.ple {
            let _ = ple.reset(s);
        }
        if let Some(ref mut eng) = self.dsv41_engram {
            eng.reset();
        }
        self.reset_looped();
        unsafe { ops_ext::rad_llm_qsa_kmx_invalidate(std::ptr::null()); }
    }

    pub fn gpu_in_place_supported(&self) -> bool {
        self.tt_qwen4.is_none() && self.tt_muse().is_none() && self.looped.is_none() && self.tp_world <= 1
    }

    pub fn clear_gpu_in_place_snap(&mut self) {
        if let Ok(mut guard) = GPU_IN_PLACE_SNAP.lock() {
            if let Some(ref mut g) = *guard {
                if g.owner_key == self.cur.ptr as usize {
                    g.tokens.clear();
                }
            }
        }
    }

    pub fn gpu_in_place_match_len(&self, salt: u64, prompt_ids: &[i32], need_ubt: bool) -> Option<usize> {
        let guard = GPU_IN_PLACE_SNAP.lock().ok()?;
        let g = guard.as_ref()?;
        let len = g.tokens.len();
        if g.owner_key == self.cur.ptr as usize && g.salt == salt && (!need_ubt || g.has_ubt) && len >= 64 && len <= prompt_ids.len() && prompt_ids.starts_with(&g.tokens) {
            Some(len)
        } else {
            None
        }
    }

    pub fn save_gpu_in_place_snap(&mut self, salt: u64, tokens: &[i32], first_tok: i32, has_ubt: bool) -> Result<()> {
        if !self.gpu_in_place_supported() || tokens.len() < 64 || tokens.len() > self.max_ctx {
            return Ok(());
        }
        let s = self.stream;
        let owner_key = self.cur.ptr as usize;
        let conv_tot: usize = self.conv_states.iter().filter_map(|x| x.as_ref().map(|b| b.len)).sum();
        let gdn_tot: usize = self.gdn_ssm_states.iter().filter_map(|x| x.as_ref().map(|b| b.len)).sum();
        let qsa_tot: usize = self.qsa.as_ref().map(|q| q.kv.iter().filter_map(|x| x.as_ref().map(|k| k.k_raw.len)).sum()).unwrap_or(0);
        let cur_bytes = self.cfg.n_embd * 4;
        let logits_bytes = self.logits_buf.len;
        let (ple_prev, ple_conv) = if let Some(ref ple) = self.ple {
            ple.save_host_state()?
        } else {
            (Vec::new(), Vec::new())
        };
        let mut guard = GPU_IN_PLACE_SNAP.lock().map_err(|_| anyhow::anyhow!("gpu snap lock poisoned"))?;
        let need_alloc = match guard.as_ref() {
            Some(g) => g.owner_key != owner_key || g.conv_buf.len < conv_tot || g.gdn_buf.len < gdn_tot || g.qsa_raw_buf.len < qsa_tot || g.last_cur_buf.len < cur_bytes || g.logits_saved.len < logits_bytes,
            None => true,
        };
        if need_alloc {
            *guard = Some(GpuInPlaceSnap {
                owner_key,
                salt: 0,
                has_ubt: false,
                tokens: Vec::new(),
                conv_buf: dev_alloc(conv_tot.max(16))?,
                gdn_buf: dev_alloc(gdn_tot.max(16))?,
                qsa_raw_buf: dev_alloc(qsa_tot.max(16))?,
                last_cur_buf: dev_alloc(cur_bytes.max(16))?,
                logits_saved: dev_alloc(logits_bytes.max(16))?,
                logits_screened: false,
                first_tok: 0,
                ple_prev_tokens: Vec::new(),
                ple_conv_states: Vec::new(),
            });
        }
        let g = guard.as_mut().unwrap();
        let mut off = 0usize;
        for st in &self.conv_states {
            if let Some(buf) = st {
                unsafe {
                    rad_hip::hipMemcpyAsync((g.conv_buf.ptr as *mut u8).add(off) as *mut core::ffi::c_void, buf.ptr, buf.len, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                }
                off += buf.len;
            }
        }
        off = 0;
        for st in &self.gdn_ssm_states {
            if let Some(buf) = st {
                unsafe {
                    rad_hip::hipMemcpyAsync((g.gdn_buf.ptr as *mut u8).add(off) as *mut core::ffi::c_void, buf.ptr, buf.len, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                }
                off += buf.len;
            }
        }
        if let Some(ref qsa) = self.qsa {
            off = 0;
            for kvl_opt in &qsa.kv {
                if let Some(ref kvl) = kvl_opt {
                    unsafe {
                        rad_hip::hipMemcpyAsync((g.qsa_raw_buf.ptr as *mut u8).add(off) as *mut core::ffi::c_void, kvl.k_raw.ptr, kvl.k_raw.len, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                    }
                    off += kvl.k_raw.len;
                }
            }
        }
        unsafe {
            let src_cur = (self.cur.ptr as *const u8).add(self.last_head_idx * cur_bytes) as *const core::ffi::c_void;
            rad_hip::hipMemcpyAsync(g.last_cur_buf.ptr, src_cur, cur_bytes, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
            if !self.logits_screened && logits_bytes > 0 {
                rad_hip::hipMemcpyAsync(g.logits_saved.ptr, self.logits_buf.ptr, logits_bytes, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
            }
        }
        g.salt = salt;
        g.has_ubt = has_ubt;
        g.tokens.clear();
        g.tokens.extend_from_slice(tokens);
        g.logits_screened = self.logits_screened;
        g.first_tok = first_tok;
        g.ple_prev_tokens = ple_prev;
        g.ple_conv_states = ple_conv;
        Ok(())
    }

    pub fn restore_gpu_in_place_snap(&mut self, exact: bool) -> Result<(usize, i32)> {
        if self.tt_qwen4.is_some() || self.tt_muse().is_some() {
            anyhow::bail!("gpu in-place snapshot unsupported on native tt engine");
        }
        self.flush_pending_multi_gdn_commit();
        self.seq0_clean = false;
        let owner_key = self.cur.ptr as usize;
        let (n, first_tok, screened, ple_prev, ple_conv) = {
            let guard = GPU_IN_PLACE_SNAP.lock().map_err(|_| anyhow::anyhow!("gpu snap lock poisoned"))?;
            let g = guard.as_ref().filter(|g| g.owner_key == owner_key && !g.tokens.is_empty()).ok_or_else(|| anyhow::anyhow!("missing gpu in-place snap"))?;
            let n = g.tokens.len();
            let first_tok = g.first_tok;
            let screened = g.logits_screened;
            let s = self.stream;
            let mut off = 0usize;
            for st in &self.conv_states {
                if let Some(buf) = st {
                    unsafe {
                        rad_hip::hipMemcpyAsync(buf.ptr, (g.conv_buf.ptr as *const u8).add(off) as *const core::ffi::c_void, buf.len, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                    }
                    off += buf.len;
                }
            }
            off = 0;
            for st in &self.gdn_ssm_states {
                if let Some(buf) = st {
                    unsafe {
                        rad_hip::hipMemcpyAsync(buf.ptr, (g.gdn_buf.ptr as *const u8).add(off) as *const core::ffi::c_void, buf.len, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                    }
                    off += buf.len;
                }
            }
            if let Some(ref qsa) = self.qsa {
                off = 0;
                for kvl_opt in &qsa.kv {
                    if let Some(ref kvl) = kvl_opt {
                        unsafe {
                            rad_hip::hipMemcpyAsync(kvl.k_raw.ptr, (g.qsa_raw_buf.ptr as *const u8).add(off) as *const core::ffi::c_void, kvl.k_raw.len, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                        }
                        off += kvl.k_raw.len;
                    }
                }
            }
            let cur_bytes = self.cfg.n_embd * 4;
            if exact {
                unsafe {
                    rad_hip::hipMemcpyAsync(self.cur.ptr, g.last_cur_buf.ptr, cur_bytes, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                    if !screened && self.logits_buf.len > 0 {
                        rad_hip::hipMemcpyAsync(self.logits_buf.ptr, g.logits_saved.ptr, self.logits_buf.len, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                    }
                }
            }
            (n, first_tok, screened, g.ple_prev_tokens.clone(), g.ple_conv_states.clone())
        };
        if let Some(ref mut ple) = self.ple {
            ple.restore_host_state(&ple_prev, &ple_conv)?;
        }
        self.pos = n;
        if exact {
            self.last_head_idx = 0;
            self.logits_screened = screened;
        }
        Ok((n, first_tok))
    }

    pub(super) fn swa_ring_supported() -> bool {
        static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *OK.get_or_init(|| {
            if cfg!(target_os = "macos")
                || std::env::var("RAD_NO_SWA_RING").ok().as_deref() == Some("1")
            {
                return false;
            }
            unsafe {
                ops_ext::rad_llm_gqa_batch_tq_dpos(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    0,
                    0,
                    0,
                    0,
                    0,
                    0.0,
                    -777,
                    0,
                ) == 777
            }
        })
    }

    pub(super) fn swa_ring_cap_for(swa_window: usize, max_batch: usize) -> usize {
        if !Self::swa_ring_supported() || swa_window == 0 {
            return 0;
        }
        (swa_window + max_batch).next_power_of_two().max(256)
    }

    pub(super) fn swa_ring_cap(&self) -> usize {
        Self::swa_ring_cap_for(self.cfg.swa_window, self.max_batch)
    }

    pub(super) fn layer_kv_cap(&self, global_li: usize, slot_ctx: usize) -> usize {
        let is_swa = self.cfg.layer_is_swa.get(global_li).copied().unwrap_or(false);
        let ring = self.swa_ring_cap();
        if is_swa && ring > 0 && ring < slot_ctx {
            ring
        } else {
            slot_ctx
        }
    }

    pub(super) fn register_kv_ring(k_ptr: *mut core::ffi::c_void, v_ptr: *mut core::ffi::c_void, ring_cap: usize) {
        if ring_cap == 0 || k_ptr.is_null() || !Self::swa_ring_supported() {
            return;
        }
        unsafe {
            let _ = ops_ext::rad_llm_qk_norm_rope_kv(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                k_ptr as *mut u16,
                v_ptr as *mut u16,
                std::ptr::null(),
                std::ptr::null(),
                0,
                0,
                0,
                0,
                0,
                ring_cap as i32,
                0.0,
                0.0,
                0,
                0.0,
                -778,
            );
        }
    }

    pub(super) fn unregister_kv_ring(k_ptr: *mut core::ffi::c_void) {
        if k_ptr.is_null() || !Self::swa_ring_supported() {
            return;
        }
        unsafe {
            let _ = ops_ext::rad_llm_qk_norm_rope_kv(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                k_ptr as *mut u16,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                0,
                0,
                0,
                0,
                0,
                0.0,
                0.0,
                0,
                0.0,
                -779,
            );
        }
    }

    pub(super) fn unregister_kv_ring_range(base_ptr: *mut core::ffi::c_void, len_bytes: usize) {
        if base_ptr.is_null() || len_bytes == 0 || !Self::swa_ring_supported() {
            return;
        }
        unsafe {
            let _ = ops_ext::rad_llm_qk_norm_rope_kv(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                base_ptr as *mut u16,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                0,
                0,
                0,
                0,
                len_bytes as i32,
                0.0,
                0.0,
                0,
                0.0,
                -780,
            );
        }
    }

    pub(super) fn post_norm_flag(&self) -> i32 {
        if (self.cfg.post_norm_eps - self.cfg.rms_eps).abs() > 1e-12 { 2 } else { 0 }
    }

    pub fn is_eos(&self, tok: i32) -> bool {
        self.cfg.eos_token_ids.contains(&tok)
    }

    pub(super) fn tt_ensure_ple_prev(&mut self, seq: usize) {
        if let Some(ref ple) = self.ple {
            let n_prev = ple.n_prev();
            let eos = ple.eos_token_id;
            while self.ple_prev_toks.len() <= seq {
                self.ple_prev_toks.push(vec![eos; n_prev]);
            }
            if self.ple_prev_toks[seq].len() != n_prev {
                self.ple_prev_toks[seq].resize(n_prev, eos);
            }
        }
    }

    pub(super) fn tt_reset_ple_prev(&mut self, seq: usize) {
        if let Some(eos) = self.ple.as_ref().map(|p| p.eos_token_id) {
            self.tt_ensure_ple_prev(seq);
            for v in &mut self.ple_prev_toks[seq] {
                *v = eos;
            }
        }
    }

    pub(super) fn tt_ple_dim(&self) -> usize {
        self.ple.as_ref().map(|p| p.ple_dim()).unwrap_or(0)
    }

    pub(super) fn tt_gather_ple_seq_into(&self, seq: usize, tokens: &[i32], out: &mut [u16]) {
        if let Some(ref ple) = self.ple {
            let empty: [i32; 0] = [];
            let prev = self.ple_prev_toks.get(seq).map(|v| v.as_slice()).unwrap_or(&empty);
            ple.gather_host_bf16_into(tokens, prev, out);
        }
    }

    pub(super) fn tt_gather_ple_seq(&self, seq: usize, tokens: &[i32]) -> Vec<u16> {
        if let Some(ref ple) = self.ple {
            let empty: [i32; 0] = [];
            let prev = self.ple_prev_toks.get(seq).map(|v| v.as_slice()).unwrap_or(&empty);
            ple.gather_host_bf16(tokens, prev)
        } else {
            Vec::new()
        }
    }

    pub(super) fn tt_gather_ple_tree(&self, seq: usize, tokens: &[i32], parents: &[i32]) -> Vec<u16> {
        if let Some(ref ple) = self.ple {
            let empty: [i32; 0] = [];
            let prev = self.ple_prev_toks.get(seq).map(|v| v.as_slice()).unwrap_or(&empty);
            ple.gather_tree_host_bf16(tokens, parents, prev)
        } else {
            Vec::new()
        }
    }

    pub(super) fn tt_advance_ple_prev(&mut self, seq: usize, tokens: &[i32]) {
        if self.ple.is_some() && !tokens.is_empty() {
            self.tt_ensure_ple_prev(seq);
            PleState::commit_prev_slice(&mut self.ple_prev_toks[seq], tokens);
        }
    }

    pub(super) fn run_dense_mlp_on(
        s: HipStream,
        mlp: &DenseMlp,
        hadamard: Option<&HadamardCtx>,
        x_q8: *const core::ffi::c_void,
        x_f32: *const f32,
        rot_buf: *mut f32,
        gate_buf: *mut f32,
        up_buf: *mut f32,
        act_buf: *mut f32,
        xq_scratch: *mut core::ffi::c_void,
        out_f32: *mut f32,
        b: usize,
        act_i: i32,
    ) -> Result<()> {
        let n_ff = mlp.w_gate.n_out as i32;
        if b >= 1
            && b <= 8
            && !mlp.rot_down
            && mlp.w_gate.bias.is_none()
            && mlp.w_up.bias.is_none()
            && mlp.w_down.bias.is_none()
        {
            if let (LinearFormat::Exl3I8(bg), LinearFormat::Exl3I8(bu), LinearFormat::Exl3I8(bd)) =
                (mlp.w_gate.fmt, mlp.w_up.fmt, mlp.w_down.fmt)
            {
                let rc = unsafe {
                    ops_ext::rad_llm_shexp_exl3_i8(
                        s,
                        mlp.w_gate.w.ptr as *const u8,
                        mlp.w_up.w.ptr as *const u8,
                        mlp.w_down.w.ptr as *const u8,
                        x_f32,
                        out_f32,
                        mlp.w_gate.n_in as i32,
                        n_ff,
                        b as i32,
                        bg as i32,
                        bu as i32,
                        bd as i32,
                        act_i,
                    )
                };
                if rc == 0 {
                    return Ok(());
                }
            }
        }
        if b == 1
            && act_i != 4
            && !mlp.rot_down
            && mlp.w_gate.fmt == LinearFormat::Q4_0
            && mlp.w_up.fmt == LinearFormat::Q4_0
            && mlp.w_gate.bias.is_none()
            && mlp.w_up.bias.is_none()
            && matches!(mlp.w_down.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
            && (mlp.w_gate.n_out & 31) == 0
            && (mlp.w_gate.n_in & 31) == 0
        {
            let act_q8 = act_buf as *mut core::ffi::c_void;
            unsafe {
                ops_ext::rad_llm_gu_act_q8_b1(
                    s,
                    mlp.w_gate.w.ptr as *const u8,
                    mlp.w_up.w.ptr as *const u8,
                    x_q8,
                    act_q8,
                    n_ff,
                    mlp.w_gate.n_in as i32,
                    act_i,
                );
            }
            mlp.w_down.matmul_prequant(s, act_q8, act_buf, out_f32, 1)?;
            return Ok(());
        }
        if b >= 65
            && Self::swa_ring_supported()
            && act_i != 2
            && act_i != 4
            && !mlp.rot_down
            && mlp.w_gate.fmt == LinearFormat::Q4_0
            && mlp.w_up.fmt == LinearFormat::Q4_0
            && mlp.w_gate.bias.is_none()
            && mlp.w_up.bias.is_none()
            && mlp.w_gate.lora.is_empty()
            && mlp.w_up.lora.is_empty()
            && (mlp.w_gate.n_out & 31) == 0
            && (mlp.w_gate.n_in & 63) == 0
        {
            let direct_fp8_dn = !cfg!(target_os = "macos")
                && mlp.w_down.fmt == LinearFormat::Q4_0
                && (n_ff & 63) == 0;
            let rc = unsafe {
                ops_ext::rad_llm_gu_act_q4_b4(
                    s,
                    mlp.w_gate.w.ptr as *const u8,
                    mlp.w_up.w.ptr as *const u8,
                    x_f32 as *const core::ffi::c_void,
                    act_buf as *mut core::ffi::c_void,
                    n_ff,
                    mlp.w_gate.n_in as i32,
                    b as i32,
                    act_i | if direct_fp8_dn { 0x300 } else { 0x100 },
                )
            };
            if rc == 0 {
                mlp.w_down.matmul(s, act_buf, xq_scratch, out_f32, b)?;
                return Ok(());
            }
            if !cfg!(target_os = "macos") {
                unsafe {
                    ops::rad_quantize_q8_1(s, x_f32, xq_scratch, mlp.w_gate.n_in as i32, b as i32);
                }
            }
        }
        let max_gu_b = if cfg!(target_os = "macos") { 16384 } else { 128 };
        let min_gu_b = if mlp.w_gate.fmt == LinearFormat::Q8_0 { 1 } else { 2 };
        if b >= min_gu_b
            && b <= max_gu_b
            && act_i != 4
            && !mlp.rot_down
            && matches!(mlp.w_gate.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
            && mlp.w_gate.fmt == mlp.w_up.fmt
            && mlp.w_gate.bias.is_none()
            && mlp.w_up.bias.is_none()
            && matches!(mlp.w_down.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
            && (mlp.w_gate.n_out & 31) == 0
            && (mlp.w_gate.n_in & 31) == 0
        {
            let act_q8 = act_buf as *mut core::ffi::c_void;
            let k_arg = if mlp.w_gate.fmt == LinearFormat::Q8_0 { -(mlp.w_gate.n_in as i32) } else { mlp.w_gate.n_in as i32 };
            let rc = unsafe {
                ops_ext::rad_llm_gu_act_q4_b4(s, mlp.w_gate.w.ptr as *const u8, mlp.w_up.w.ptr as *const u8, x_q8, act_q8, n_ff, k_arg, b as i32, act_i)
            };
            if rc == 0 {
                mlp.w_down.matmul_prequant(s, act_q8, act_buf, out_f32, b)?;
                return Ok(());
            }
        }
        if b == 1
            && act_i != 4
            && mlp.w_gate.fmt == LinearFormat::Q2_0
            && mlp.w_up.fmt == LinearFormat::Q2_0
            && mlp.w_gate.bias.is_none()
            && mlp.w_up.bias.is_none()
            && mlp.w_down.fmt == LinearFormat::Q2_0
            && (mlp.w_gate.n_in & 63) == 0
        {
            unsafe {
                ops_ext::rad_llm_gu_act_q2_0_b1(
                    s,
                    mlp.w_gate.w.ptr as *const u8,
                    mlp.w_up.w.ptr as *const u8,
                    x_f32,
                    act_buf,
                    n_ff,
                    mlp.w_gate.n_in as i32,
                    act_i,
                );
            }
            let dn_in = if mlp.rot_down {
                if let Some(h) = hadamard {
                    unsafe {
                        ops_ext::rad_llm_fwht(
                            s,
                            act_buf,
                            h.signs_ptr(mlp.w_down.n_in),
                            rot_buf,
                            mlp.w_down.n_in as i32,
                            1,
                            h.block_size as i32,
                            h.fwd_mode(),
                            0,
                            0,
                            0,
                        );
                    }
                    rot_buf as *const f32
                } else {
                    act_buf as *const f32
                }
            } else {
                act_buf as *const f32
            };
            mlp.w_down.matmul_prequant(s, xq_scratch, dn_in, out_f32, 1)?;
            return Ok(());
        }
        let mut gu_pair_done = false;
        if act_i != 4 && !cfg!(target_os = "macos") && b >= 17 && b <= 64 && mlp.w_gate.fmt == LinearFormat::Q8_0 && mlp.w_up.fmt == LinearFormat::Q8_0 && mlp.w_gate.bias.is_none() && mlp.w_up.bias.is_none() && (mlp.w_gate.n_out & 63) == 0 && (mlp.w_gate.n_in & 63) == 0 {
            gu_pair_done = unsafe { ops_ext::rad_llm_pair_q4_b14(s, mlp.w_gate.w.ptr as *const u8, mlp.w_up.w.ptr as *const u8, x_q8, gate_buf, up_buf, n_ff, n_ff, -(mlp.w_gate.n_in as i32), b as i32) == 0 };
        }
        if !gu_pair_done {
            #[cfg(target_os = "macos")]
            if b >= 512 && !mlp.rot_down && act_i != 2 && act_i != 4 && (n_ff & 255) == 0 && n_ff <= 32768 {
                unsafe { ops_ext::rad_mtl_expect_f16_out(gate_buf as *const core::ffi::c_void); }
            }
            mlp.w_gate.matmul_prequant(s, x_q8, x_f32, gate_buf, b)?;
            if act_i != 4 {
                #[cfg(target_os = "macos")]
                if b >= 512 && !mlp.rot_down && act_i != 2 && (n_ff & 255) == 0 && n_ff <= 32768 {
                    unsafe { ops_ext::rad_mtl_expect_f16_out(up_buf as *const core::ffi::c_void); }
                }
                mlp.w_up.matmul_prequant(s, x_q8, x_f32, up_buf, b)?;
            }
        }
        #[cfg(target_os = "macos")]
        if mlp.rot_down && (n_ff & 1023) == 0 {
            if let Some(h) = hadamard {
                if h.block_size == 1024 && !h.signs_after {
                    unsafe { ops_ext::rad_llm_act_mul_fwht(s, gate_buf, up_buf, h.signs_ptr(mlp.w_down.n_in), rot_buf, n_ff, b as i32, act_i); }
                    mlp.w_down.matmul(s, rot_buf, xq_scratch, out_f32, b)?;
                    return Ok(());
                }
            }
        }
        let need_q8 = if mlp.rot_down {
            0
        } else {
            match mlp.w_down.fmt {
                LinearFormat::Q4_0 => 2,
                LinearFormat::Q8_0 => 1,
                _ => 0,
            }
        };
        unsafe {
            if act_i == 2 {
                ops_ext::rad_llm_situ_mul(s, gate_buf, up_buf, act_buf, n_ff * b as i32, 4.0);
                if need_q8 != 0 {
                    ops::rad_quantize_q8_1(s, act_buf, xq_scratch, n_ff, b as i32);
                }
            } else {
                ops_ext::rad_llm_act_mul_q8(s, gate_buf, up_buf, act_buf, xq_scratch, n_ff, b as i32, act_i, need_q8);
            }
        }
        if need_q8 != 0 {
            mlp.w_down.matmul_prequant(s, xq_scratch, act_buf, out_f32, b)?;
        } else if mlp.rot_down {
            if let Some(h) = hadamard {
                unsafe {
                    ops_ext::rad_llm_fwht(
                        s,
                        act_buf,
                        h.signs_ptr(mlp.w_down.n_in),
                        rot_buf,
                        mlp.w_down.n_in as i32,
                        b as i32,
                        h.block_size as i32,
                        h.fwd_mode(),
                        0,
                        0,
                        0,
                    );
                }
                mlp.w_down.matmul(s, rot_buf, xq_scratch, out_f32, b)?;
            } else {
                mlp.w_down.matmul(s, act_buf, xq_scratch, out_f32, b)?;
            }
        } else {
            mlp.w_down.matmul(s, act_buf, xq_scratch, out_f32, b)?;
        }
        Ok(())
    }

    pub(super) fn route_topk(&self, logits: &[f32], bias: Option<&[f32]>) -> Vec<(usize, f32)> {
        let n_exp = logits.len();
        let topk = self.cfg.n_expert_used.min(n_exp).max(1);
        let mut probs = vec![0.0f32; n_exp];
        if self.cfg.moe_router_mode == 2 {
            for i in 0..n_exp {
                let x = logits[i];
                let sp = if x > 20.0 { x } else { (1.0f32 + x.exp()).ln() };
                probs[i] = sp.max(0.0).sqrt();
            }
        } else if self.cfg.moe_sigmoid_router {
            for i in 0..n_exp {
                probs[i] = 1.0f32 / (1.0f32 + (-logits[i]).exp());
            }
        } else {
            let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for i in 0..n_exp {
                let v = (logits[i] - max_v).exp();
                probs[i] = v;
                sum += v;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            for p in &mut probs {
                *p *= inv;
            }
        }
        let mut order: Vec<(usize, f32)> = (0..n_exp)
            .map(|i| {
                let s = probs[i] + bias.map(|b| b[i]).unwrap_or(0.0);
                (i, s)
            })
            .collect();
        order.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut sel: Vec<(usize, f32)> = order.into_iter().take(topk).map(|(i, _)| (i, probs[i])).collect();
        if self.cfg.moe_norm_topk {
            let sum: f32 = sel.iter().map(|(_, w)| *w).sum();
            if sum > 0.0 {
                for (_, w) in &mut sel {
                    *w /= sum;
                }
            }
        }
        let sc = self.cfg.moe_router_scale;
        if sc != 1.0 {
            for (_, w) in &mut sel {
                *w *= sc;
            }
        }
        sel
    }

    fn forward_chunk(
        &mut self,
        tokens: &[i32],
        pos_ids: &[i32],
        kv_pos0: usize,
        attn_mask: Option<&[i32]>,
        capture_layers: Option<&mut Vec<(usize, Vec<f32>)>>,
    ) -> Result<()> {
        self.forward_chunk_ext(Some(tokens), None, pos_ids, kv_pos0, attn_mask, capture_layers, None)
    }

    pub(super) fn forward_chunk_ext(
        &mut self,
        tokens: Option<&[i32]>,
        hidden_in: Option<&[f32]>,
        pos_ids: &[i32],
        kv_pos0: usize,
        attn_mask: Option<&[i32]>,
        mut capture_layers: Option<&mut Vec<(usize, Vec<f32>)>>,
        mut allreduce: Option<&mut dyn FnMut(&mut [f32], u32) -> Result<()>>,
    ) -> Result<()> {
        let b = pos_ids.len();
        self.seq0_clean = false;
        if !self.graph_capturing {
            self.flush_pending_multi_gdn_commit();
        }
        if b == 0 || b > self.max_batch {
            anyhow::bail!("invalid chunk size {b} (max {})", self.max_batch);
        }
        let s = self.stream;
        if !self.graph_capturing {
            let pos_bytes = unsafe { std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, b * 4) };
            dev_copy_from(&mut self.d_pos, pos_bytes, Some(s))?;
            let kv_pos: Vec<i32> = (0..b).map(|i| (kv_pos0 + i) as i32).collect();
            let kv_pos_bytes = unsafe { std::slice::from_raw_parts(kv_pos.as_ptr() as *const u8, b * 4) };
            dev_copy_from(&mut self.d_kv_pos, kv_pos_bytes, Some(s))?;
        }
        let use_mask = if let Some(m) = attn_mask {
            let mb = unsafe { std::slice::from_raw_parts(m.as_ptr() as *const u8, b * 4) };
            dev_copy_from(&mut self.d_mask, mb, Some(s))?;
            1
        } else {
            0
        };

        let n_embd = self.cfg.n_embd as i32;
        #[cfg(target_os = "macos")]
        let had_embed_patches = !self.pending_embed_patches.is_empty();
        if let Some(toks) = tokens {
            if let Some(ref he) = self.host_embd {
                he.lookup_batch_to_dev(s, toks, &mut self.cur)?;
            } else {
                if !self.graph_capturing {
                    let tok_bytes = unsafe { std::slice::from_raw_parts(toks.as_ptr() as *const u8, b * 4) };
                    dev_copy_from(&mut self.d_toks, tok_bytes, Some(s))?;
                }
                unsafe {
                    let rc = ops_ext::rad_llm_embed_lookup(
                        s,
                        self.tok_embd.ptr as *const u8,
                        self.d_toks.ptr as *const i32,
                        self.cur.ptr as *mut f32,
                        n_embd,
                        b as i32,
                        self.tok_embd_fmt,
                        self.cfg.embd_scale,
                    );
                    if rc != 0 {
                        anyhow::bail!("rad_llm_embed_lookup failed rc={rc}");
                    }
                }
            }
            if let Some(ref ones) = self.embed_norm_ones {
                unsafe {
                    ops_ext::rad_llm_rmsnorm(
                        s,
                        self.cur.ptr as *const f32,
                        ones.ptr as *const f32,
                        self.cur.ptr as *mut f32,
                        n_embd,
                        b as i32,
                        self.cfg.rms_eps,
                        0.0,
                    );
                }
            }
            unsafe {
                if !self.pending_embed_patches.is_empty() {
                    let patches: Vec<(usize, Vec<f32>)> = self.pending_embed_patches.drain(..).collect();
                    let row_bytes = self.cfg.n_embd * 4;
                    for (local_row, vals) in &patches {
                        let n_rows = vals.len() / self.cfg.n_embd;
                        if *local_row + n_rows > b || n_rows == 0 {
                            continue;
                        }
                        let dst = (self.cur.ptr as *mut u8).add(*local_row * row_bytes) as *mut core::ffi::c_void;
                        let mrc = rad_hip::hipMemcpyAsync(
                            dst,
                            vals.as_ptr() as *const core::ffi::c_void,
                            n_rows * row_bytes,
                            rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                            s,
                        );
                        if mrc != rad_hip::HIP_SUCCESS {
                            anyhow::bail!("vision embed override memcpy failed rc={mrc}");
                        }
                    }
                    let src = rad_hip::hipStreamSynchronize(s);
                    if src != rad_hip::HIP_SUCCESS {
                        anyhow::bail!("vision embed override sync failed rc={src}");
                    }
                }
                if self.inv_embd {
                    if let Some(ref h) = self.hadamard {
                        ops_ext::rad_llm_fwht(s, self.cur.ptr as *const f32, h.signs_ptr(self.cfg.n_embd), self.cur.ptr as *mut f32, n_embd, b as i32, h.block_size as i32, h.inv_mode(), 0, 0, 0);
                    }
                }
            }
        } else if let Some(hin) = hidden_in {
            if let Some(ref mut hc) = self.hc {
                let need = b * hc.hc_dim;
                if hin.len() < need {
                    anyhow::bail!("hidden_in len {} < expected hc_dim {}", hin.len(), need);
                }
                let raw = unsafe { std::slice::from_raw_parts(hin.as_ptr() as *const u8, need * 4) };
                dev_copy_from(&mut hc.streams, raw, Some(s))?;
            } else {
                let need = b * self.cfg.n_embd;
                if hin.len() < need {
                    anyhow::bail!("hidden_in len {} < expected {}", hin.len(), need);
                }
                let raw = unsafe { std::slice::from_raw_parts(hin.as_ptr() as *const u8, need * 4) };
                dev_copy_from(&mut self.cur, raw, Some(s))?;
            }
        } else {
            anyhow::bail!("forward_chunk_ext requires tokens or hidden_in");
        }

        self.maybe_capture_layer(0, b, true, &mut capture_layers)?;

        let neox = if self.cfg.rope_neox { 1 } else { 0 };
        let act_i = self.cfg.act_kind as i32;
        #[cfg(target_os = "macos")]
        if (b >= 128 || (b >= 64 && self.cfg.n_embd >= 2560)) && !self.ane_prewarmed && self.hadamard.is_none() {
            self.ane_prewarmed = true;
            let mut wgs: Vec<*const u8> = Vec::new();
            let mut wus: Vec<*const u8> = Vec::new();
            let mut wds: Vec<*const u8> = Vec::new();
            let mut fmts: Vec<i32> = Vec::new();
            let mut nffs: Vec<i32> = Vec::new();
            let compact_nax = unsafe { ops_ext::rad_mtl_is_compact_nax() != 0 };
            let ane_moe = std::env::var("RAD_ANE_MOE")
                .map(|v| v != "0")
                .unwrap_or(compact_nax);
            for l in &self.layers {
                if let Some(mlp) = match &l.ffn { StdFfn::Dense(m) => Some(m), StdFfn::MoeStacked(m) if ane_moe => m.shared.as_ref(), _ => None } {
                    if mlp.w_gate.bias.is_none()
                        && mlp.w_up.bias.is_none()
                        && mlp.w_down.bias.is_none()
                        && mlp.w_gate.fmt == mlp.w_up.fmt
                        && mlp.w_gate.fmt == mlp.w_down.fmt
                    {
                        let fc = match mlp.w_gate.fmt {
                            LinearFormat::Q4_0 => 0,
                            LinearFormat::Q8_0 => 1,
                            LinearFormat::Q2_0 => 2,
                            LinearFormat::Bf16 => 3,
                            LinearFormat::F32 => 4,
                            _ => -1,
                        };
                        if fc >= 0 {
                            wgs.push(mlp.w_gate.w.ptr as *const u8);
                            wus.push(mlp.w_up.w.ptr as *const u8);
                            wds.push(mlp.w_down.w.ptr as *const u8);
                            fmts.push(fc);
                            nffs.push(mlp.w_gate.n_out as i32);
                        }
                    }
                }
            }
            if !wgs.is_empty() {
                unsafe {
                    ops_ext::rad_ane_llm_swiglu_prewarm(
                        wgs.as_ptr(),
                        wus.as_ptr(),
                        wds.as_ptr(),
                        fmts.as_ptr(),
                        nffs.as_ptr(),
                        wgs.len() as i32,
                        n_embd,
                        act_i,
                    );
                }
            }
        }
        let is_decode = b == 1 && use_mask == 0;
        let allow_defer = capture_layers.is_none() && self.hc.is_none() && self.dsv41_mhc.is_none();
        if let Some(toks) = tokens {
            if !self.graph_capturing {
                if let Some(ref mut ple) = self.ple {
                    ple.prepare_seq(s, toks, true)?;
                }
                if let Some(ref mut eng) = self.dsv41_engram {
                    eng.push_tokens(kv_pos0, toks);
                }
            }
            if let Some(ref hc) = self.hc {
                hc.init_from_embd(s, &self.cur, b)?;
            }
            if let Some(ref dsv_mhc) = self.dsv41_mhc {
                dsv_mhc.init_from_embd(s, &self.cur, b)?;
            }
        }
        let skip_tail = if self.skip_last_layer_tail == 0
            && AUTO_SKIP_LAST_TAIL.load(std::sync::atomic::Ordering::Relaxed)
            && b >= 4
            && self.has_lm_head
        {
            1
        } else {
            self.skip_last_layer_tail
        };
        self.skip_last_layer_tail = 0;
        let mut has_pending_res = false;
        let mut pending_post_ffn: *const f32 = std::ptr::null();
        let mut hc_next_norm_done = false;
        let mut hc_next_pre_attn_done = false;
        let mut hc_bf16_on = false;
        let use_block_input_tap = self.use_hc_block_input_tap();
        let min_hc_bf16_b = if cfg!(target_os = "macos") { 17 } else { 64 };
        let allow_hc_bf16 = b >= min_hc_bf16_b && self.tp_world <= 1 && self.looped.is_none() && (use_block_input_tap || (capture_layers.is_none() && self.prefill_cap.is_none())) && allreduce.is_none() && (2..self.layers.len()).all(|k| self.ple.as_ref().map_or(true, |p| p.layer_slot_idx(self.layer_offset + k).is_none()));
        if let Some(ref hc) = self.hc { hc.clear_prefill_bf16(s); }
        let visits = self.build_visit_schedule();
        for &(li, pass) in &visits {
            let global_li = self.layer_offset + li;
            self.loop_before_visit(li, pass, b)?;
            if pass == 0 {
                if let Some(ref hc) = self.hc {
                    if let Some(ref ple) = self.ple {
                        ple.apply_seq(s, global_li, &hc.streams, self.xq_buf.ptr, b, self.cfg.rms_eps)?;
                    }
                }
                if let (Some(ref dsv_mhc), Some(ref mut eng)) = (&self.dsv41_mhc, &mut self.dsv41_engram) {
                    eng.apply_layer(s, global_li, &dsv_mhc.streams, self.xq_buf.ptr, kv_pos0, b, self.cfg.rms_eps)?;
                }
            }
            let kv_idx = if self.kv.len() == 1 { 0 } else { li };
            let is_swa = self.cfg.layer_is_swa.get(global_li).copied().unwrap_or(false);
            let layer_swa = if is_swa { self.cfg.swa_window as i32 } else { 0 };
            let no_rope = self.cfg.layer_no_rope.get(global_li).copied().unwrap_or(false);
            let layer_rope_dim = if no_rope {
                0
            } else if !is_swa && self.cfg.rope_full_head_split {
                self.cfg.rope_dim_full as i32
            } else {
                self.cfg.rope_dim as i32
            };
            let layer_neox = if !is_swa && self.cfg.rope_full_head_split { 2 } else { neox };
            let layer_theta = if is_swa { self.cfg.rope_theta_local } else { self.cfg.rope_theta };

            let ffn_q8_ready;
            let ffn_rot_fused;
            {
                let layer = &self.layers[li];
                let attn_rot_in = match &layer.attn {
                    StdAttn::ShortConv(sc) => sc.rot_in,
                    StdAttn::Gqa(gqa) => gqa.rot_in,
                    StdAttn::Gdn(gdn) => gdn.rot_in,
                    StdAttn::Mla(_) | StdAttn::Dsv41(_) => false,
                };
                let attn_needs_q8 = match &layer.attn {
                    StdAttn::ShortConv(sc) => matches!(sc.in_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0),
                    StdAttn::Gqa(gqa) => matches!(gqa.wq.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) || self.qsa.is_some(),
                    StdAttn::Gdn(gdn) => matches!(gdn.wqkv.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0),
                    StdAttn::Mla(_) => true,
                    StdAttn::Dsv41(_) => false,
                };
                let attn_direct_fp8 = !cfg!(target_os = "macos")
                    && b >= 65
                    && Self::swa_ring_supported()
                    && self.hc.is_none()
                    && self.dsv41_mhc.is_none()
                    && self.qsa.is_none()
                    && !attn_rot_in
                    && (n_embd & 63) == 0
                    && matches!(&layer.attn, StdAttn::Gqa(gqa) if gqa.wq.fmt == LinearFormat::Q4_0
                        && gqa.wk.fmt == LinearFormat::Q4_0
                        && gqa.wv.fmt == LinearFormat::Q4_0
                        && gqa.wq.lora.is_empty()
                        && gqa.wk.lora.is_empty()
                        && gqa.wv.lora.is_empty()
                        && gqa.attn_gate.as_ref().map_or(true, |ag| ag.fmt == LinearFormat::Q4_0 && ag.lora.is_empty()));
                let attn_fuse_q8 = if (b == 1 || cfg!(target_os = "macos")) && attn_needs_q8 && !attn_rot_in && self.hc.is_none() && self.dsv41_mhc.is_none() && (n_embd & 31) == 0 { 1 } else { 0 };
                let delta_ptr = if has_pending_res { self.proj_out.ptr as *const f32 } else { std::ptr::null() };
                let post_ptr = if has_pending_res { pending_post_ffn } else { std::ptr::null() };
                #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
                let mut attn_rot_done = false;
                #[cfg(target_os = "macos")]
                if b <= 32 && attn_rot_in && attn_fuse_q8 == 0 && (n_embd & 1023) == 0 && n_embd <= 8192 {
                    if let Some(ref h) = self.hadamard {
                        if h.block_size == 1024 && !h.signs_after {
                            let wn = if matches!(layer.attn, StdAttn::Gdn(_)) { 1 } else { 0 };
                            unsafe { ops_ext::rad_llm_post_res_rmsnorm_fwht(s, self.cur.ptr as *mut f32, delta_ptr, post_ptr, layer.attn_norm.ptr as *const f32, h.signs_ptr(self.cfg.n_embd), self.norm_buf.ptr as *mut f32, self.rot_buf.ptr as *mut f32, n_embd, b as i32, self.cfg.rms_eps, self.cfg.norm_weight_offset, wn); }
                            attn_rot_done = true;
                        }
                    }
                }
                let mut hc_attn_q8_ready = false;
                #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
                let mut l0_table_hit = false;
                #[cfg(target_os = "macos")]
                if li == 0
                    && pass == 0
                    && !self.graph_capturing
                    && !had_embed_patches
                    && b <= 64
                    && capture_layers.is_none()
                    && self.prefill_cap.is_none()
                    && !self.anchor_tap_layers.contains(&0)
                    && self.ple.as_ref().map_or(true, |p| p.layer_slot_idx(global_li).is_none())
                {
                    if let (Some(toks), Some(ref hc), StdAttn::Gdn(gdn)) = (tokens, &self.hc, &layer.attn) {
                        if let Some((ref tbl, vocab)) = &hc.l0_table {
                        if toks.len() == b && toks.iter().all(|&t| t >= 0 && (t as usize) < *vocab) {
                            let rc = unsafe {
                                q4hc::rad_mtl_qwen4_l0_gather_f16(
                                    s,
                                    tbl.ptr,
                                    self.d_toks.ptr as *const i32,
                                    self.bcx_buf.ptr as *mut f32,
                                    self.gdn_z_buf.ptr as *mut f32,
                                    self.gdn_alpha_buf.ptr as *mut f32,
                                    self.gdn_beta_buf.ptr as *mut f32,
                                    hc.inject_g_buf.ptr as *mut f32,
                                    gdn.wqkv.n_out as i32,
                                    gdn.wgate.n_out as i32,
                                    gdn.walpha.n_out as i32,
                                    gdn.wbeta.n_out as i32,
                                    hc.hc_mult as i32,
                                    b as i32,
                                )
                            };
                            if rc == 0 {
                                l0_table_hit = true;
                                hc_attn_q8_ready = true;
                            }
                        }
                        }
                    }
                }
                if l0_table_hit {
                } else if let Some(ref dsv_mhc) = self.dsv41_mhc {
                    dsv_mhc.pre_attn(s, li, &layer.attn_norm, &self.norm_buf, self.xq_buf.ptr, b, self.cfg.rms_eps)?;
                } else if let Some(ref hc) = self.hc {
                    #[cfg(target_os = "macos")]
                    if mtl_hc_pre_attn_can_skip_f32(
                        hc_bf16_on,
                        b,
                        hc_next_pre_attn_done,
                        attn_rot_in,
                        attn_needs_q8,
                        use_block_input_tap,
                        capture_layers.is_some(),
                        self.prefill_cap.is_some(),
                        classify_next_attn_f32(&layer.attn),
                        self.qsa.is_some(),
                        match &layer.attn {
                            StdAttn::Gdn(gdn) => {
                                gdn.walpha.fmt == LinearFormat::F32
                                    && gdn.wbeta.fmt == LinearFormat::F32
                                    && gdn.walpha.bias.is_none()
                                    && gdn.wbeta.bias.is_none()
                                    && (gdn.walpha.n_out & 31) == 0
                                    && (gdn.wbeta.n_out & 31) == 0
                                    && (gdn.walpha.n_in & 31) == 0
                            }
                            _ => false,
                        },
                    ) {
                        unsafe { ops_ext::rad_mtl_expect_f16_out(self.norm_buf.ptr); }
                    }
                    if hc_next_pre_attn_done {
                        hc_attn_q8_ready = true;
                        hc_next_pre_attn_done = false;
                        hc_next_norm_done = false;
                    } else if hc_next_norm_done {
                        hc_attn_q8_ready = hc.pre_sublayer_from_normed(s, li, false, &self.norm_buf, self.xq_buf.ptr, b, attn_needs_q8 && !attn_rot_in)?;
                        hc_next_norm_done = false;
                    } else {
                        hc_attn_q8_ready = hc.pre_sublayer(s, li, false, &mut self.norm_buf, self.xq_buf.ptr, b, self.cfg.rms_eps, self.cfg.norm_weight_offset, attn_needs_q8 && !attn_rot_in)?;
                    }
                    hc.sync_prefill_bf16(s, b, li, self.layers.len(), allow_hc_bf16, &mut hc_bf16_on);
                    if use_block_input_tap {
                        self.maybe_capture_layer(global_li, b, true, &mut capture_layers)?;
                    }
                } else if !attn_rot_done {
                    let attn_norm_flags = if attn_direct_fp8 {
                        let skip_f32 = if li + 1 < self.layers.len() { 8 } else { 0 };
                        4 | skip_f32
                    } else {
                        attn_fuse_q8
                    };
                    unsafe { ops_ext::rad_llm_post_res_rmsnorm_q8(s, self.cur.ptr as *mut f32, delta_ptr, post_ptr, layer.attn_norm.ptr as *const f32, self.norm_buf.ptr as *mut f32, self.xq_buf.ptr, n_embd, b as i32, self.cfg.rms_eps, self.cfg.norm_weight_offset, attn_norm_flags | self.post_norm_flag()); }
                }
                let attn_x_ptr = if attn_rot_done {
                    self.rot_buf.ptr as *const f32
                } else if attn_rot_in {
                    if let Some(ref h) = self.hadamard {
                        unsafe { ops_ext::rad_llm_fwht(s, self.norm_buf.ptr as *const f32, h.signs_ptr(self.cfg.n_embd), self.rot_buf.ptr as *mut f32, n_embd, b as i32, h.block_size as i32, h.fwd_mode(), 0, 0, 0); }
                        self.rot_buf.ptr as *const f32
                    } else {
                        self.norm_buf.ptr as *const f32
                    }
                } else {
                    self.norm_buf.ptr as *const f32
                };
                if attn_needs_q8 && attn_fuse_q8 == 0 && !hc_attn_q8_ready && !attn_direct_fp8 {
                    unsafe {
                        ops::rad_quantize_q8_1(s, attn_x_ptr, self.xq_buf.ptr, n_embd, b as i32);
                    }
                }
                has_pending_res = false;
                pending_post_ffn = std::ptr::null();

                match &layer.attn {
                    StdAttn::ShortConv(sc) => {
                        sc.in_proj.matmul_prequant(s, self.xq_buf.ptr, attn_x_ptr, self.bcx_buf.ptr as *mut f32, b)?;
                        let st_ptr = self.conv_states[li]
                            .as_ref()
                            .ok_or_else(|| anyhow::anyhow!("missing conv state for layer {li}"))?
                            .ptr as *mut f32;
                        let sc_dim = sc.out_proj.n_in as i32;
                        let sc_q8 = if b == 1
                            && !sc.rot_o
                            && matches!(sc.out_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                            && (sc_dim & 31) == 0
                        {
                            1
                        } else {
                            0
                        };
                        unsafe {
                            ops_ext::rad_llm_lfm_shortconv(
                                s,
                                self.bcx_buf.ptr as *const f32,
                                sc.conv_w.ptr as *const f32,
                                st_ptr,
                                self.attn_out.ptr as *mut f32,
                                self.xq_buf.ptr,
                                sc_dim,
                                sc.l_cache as i32,
                                b as i32,
                                sc_q8,
                            );
                        }
                        if sc_q8 != 0 {
                            sc.out_proj.matmul_prequant(s, self.xq_buf.ptr, self.attn_out.ptr as *const f32, self.proj_out.ptr as *mut f32, b)?;
                        } else if sc.rot_o {
                            if let Some(ref h) = self.hadamard {
                                unsafe {
                                    ops_ext::rad_llm_fwht(
                                        s,
                                        self.attn_out.ptr as *const f32,
                                        h.signs_ptr(sc.out_proj.n_in),
                                        self.rot_buf.ptr as *mut f32,
                                        sc.out_proj.n_in as i32,
                                        b as i32,
                                        h.block_size as i32,
                                        h.fwd_mode(),
                                        0,
                                        0,
                                        0,
                                    );
                                }
                                sc.out_proj.matmul(s, self.rot_buf.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                            } else {
                                sc.out_proj.matmul(s, self.attn_out.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                            }
                        } else {
                            sc.out_proj.matmul(s, self.attn_out.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                        }
                    }
                    StdAttn::Gdn(gdn) => {
                        if !l0_table_hit {
                        #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
                        let mut gdn_in4_done = false;
                        #[cfg(target_os = "macos")]
                        if b >= 1
                            && b <= 64
                            && !gdn.rot_in
                            && gdn.wqkv.fmt == LinearFormat::Q4_0
                            && gdn.wgate.fmt == LinearFormat::Q4_0
                            && gdn.walpha.fmt == LinearFormat::F32
                            && gdn.wbeta.fmt == LinearFormat::F32
                            && gdn.wqkv.bias.is_none()
                            && gdn.wgate.bias.is_none()
                            && gdn.walpha.bias.is_none()
                            && gdn.wbeta.bias.is_none()
                            && gdn.wqkv.n_in == gdn.walpha.n_in
                        {
                            gdn_in4_done = unsafe {
                                q4hc::rad_mtl_gdn_in4_q4_f16(
                                    s,
                                    gdn.wqkv.w.ptr as *const u8,
                                    gdn.wgate.w.ptr as *const u8,
                                    gdn.walpha.w.ptr as *const f32,
                                    gdn.wbeta.w.ptr as *const f32,
                                    self.xq_buf.ptr,
                                    self.norm_buf.ptr as *const f32,
                                    self.bcx_buf.ptr as *mut f32,
                                    self.gdn_z_buf.ptr as *mut f32,
                                    self.gdn_alpha_buf.ptr as *mut f32,
                                    self.gdn_beta_buf.ptr as *mut f32,
                                    gdn.wqkv.n_out as i32,
                                    gdn.wgate.n_out as i32,
                                    gdn.walpha.n_out as i32,
                                    gdn.wbeta.n_out as i32,
                                    gdn.wqkv.n_in as i32,
                                    b as i32,
                                ) == 0
                            };
                        }
                        if !gdn_in4_done {
                        #[cfg(target_os = "macos")]
                        let gdn_conc = b >= 512;
                        #[cfg(target_os = "macos")]
                        if gdn_conc {
                            unsafe { q4hc::rad_mtl_concurrent_enter(s); }
                        }
                        if b == 1
                            && gdn.wqkv.fmt == LinearFormat::Q2_0
                            && gdn.wgate.fmt == LinearFormat::Q2_0
                            && gdn.wqkv.bias.is_none()
                            && gdn.wgate.bias.is_none()
                            && (gdn.wqkv.n_in & 63) == 0
                        {
                            unsafe {
                                ops_ext::rad_llm_qkv_q2_0_b1(
                                    s,
                                    gdn.wqkv.w.ptr as *const u8,
                                    gdn.wgate.w.ptr as *const u8,
                                    std::ptr::null(),
                                    attn_x_ptr,
                                    self.bcx_buf.ptr as *mut f32,
                                    self.gdn_z_buf.ptr as *mut f32,
                                    std::ptr::null_mut(),
                                    gdn.wqkv.n_out as i32,
                                    gdn.wgate.n_out as i32,
                                    gdn.wqkv.n_in as i32,
                                );
                            }
                        } else {
                            let max_pair_b = 64;
                            let mut gdn_pair_done = false;
                            if b >= 1 && b <= max_pair_b && matches!(gdn.wqkv.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && gdn.wqkv.fmt == gdn.wgate.fmt && gdn.wqkv.bias.is_none() && gdn.wgate.bias.is_none() {
                                let k_arg = if gdn.wqkv.fmt == LinearFormat::Q8_0 { -(gdn.wqkv.n_in as i32) } else { gdn.wqkv.n_in as i32 };
                                gdn_pair_done = unsafe { ops_ext::rad_llm_pair_q4_b14(s, gdn.wqkv.w.ptr as *const u8, gdn.wgate.w.ptr as *const u8, self.xq_buf.ptr, self.bcx_buf.ptr as *mut f32, self.gdn_z_buf.ptr as *mut f32, gdn.wqkv.n_out as i32, gdn.wgate.n_out as i32, k_arg, b as i32) == 0 };
                            }
                            if !gdn_pair_done {
                                if let (LinearFormat::TtResident(h0), LinearFormat::TtResident(h1)) = (gdn.wqkv.fmt, gdn.wgate.fmt) {
                                    if gdn.wqkv.bias.is_none() && gdn.wgate.bias.is_none() && gdn.wqkv.lora.is_empty() && gdn.wgate.lora.is_empty() {
                                        gdn_pair_done = rad_tenstorrent::resident::matmul_pair_resident(
                                            attn_x_ptr,
                                            h0,
                                            h1,
                                            self.bcx_buf.ptr as *mut f32,
                                            self.gdn_z_buf.ptr as *mut f32,
                                            b,
                                            gdn.wqkv.n_in,
                                            gdn.wqkv.n_out,
                                            gdn.wgate.n_out,
                                        );
                                    }
                                }
                            }
                            if !gdn_pair_done {
                                #[cfg(target_os = "macos")]
                                if b >= 512 && !gdn.rot_o && gdn.d_conv == 4 {
                                    unsafe { ops_ext::rad_mtl_expect_f16_out(self.bcx_buf.ptr); }
                                }
                                gdn.wqkv.matmul_prequant(s, self.xq_buf.ptr, attn_x_ptr, self.bcx_buf.ptr as *mut f32, b)?;
                                #[cfg(target_os = "macos")]
                                if gdn_conc {
                                    unsafe { q4hc::rad_mtl_next_no_barrier(s); }
                                }
                                #[cfg(target_os = "macos")]
                                if b >= 512 && !gdn.rot_o && gdn.n_v_heads == 32 && gdn.head_dim == 128 {
                                    unsafe { ops_ext::rad_mtl_expect_f16_out(self.gdn_z_buf.ptr); }
                                }
                                gdn.wgate.matmul_prequant(s, self.xq_buf.ptr, attn_x_ptr, self.gdn_z_buf.ptr as *mut f32, b)?;
                            }
                        }
                        #[cfg(target_os = "macos")]
                        if gdn_conc {
                            unsafe { q4hc::rad_mtl_next_no_barrier(s); }
                        }
                        let pair_done = if gdn.walpha.fmt == LinearFormat::F32 && gdn.wbeta.fmt == LinearFormat::F32 && gdn.walpha.bias.is_none() && gdn.wbeta.bias.is_none() && (gdn.walpha.n_in & 3) == 0 {
                            if b == 1 {
                                unsafe { ops_ext::rad_llm_gemv_f16_pair_b1(s, gdn.walpha.w.ptr as *const f32, gdn.wbeta.w.ptr as *const f32, self.norm_buf.ptr as *const f32, self.gdn_alpha_buf.ptr as *mut f32, self.gdn_beta_buf.ptr as *mut f32, gdn.walpha.n_out as i32, gdn.wbeta.n_out as i32, gdn.walpha.n_in as i32) == 0 }
                            } else if b >= 2 {
                                unsafe { ops_ext::rad_llm_gemv_f16_pair_b4(s, gdn.walpha.w.ptr as *const f32, gdn.wbeta.w.ptr as *const f32, self.norm_buf.ptr as *const f32, self.gdn_alpha_buf.ptr as *mut f32, self.gdn_beta_buf.ptr as *mut f32, gdn.walpha.n_out as i32, gdn.wbeta.n_out as i32, gdn.walpha.n_in as i32, b as i32) == 0 }
                            } else { false }
                        } else { false };
                        if !pair_done {
                            gdn.walpha.matmul(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, self.gdn_alpha_buf.ptr as *mut f32, b)?;
                            gdn.wbeta.matmul(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, self.gdn_beta_buf.ptr as *mut f32, b)?;
                        }
                        #[cfg(target_os = "macos")]
                        if gdn_conc {
                            unsafe { q4hc::rad_mtl_concurrent_leave(s); }
                        }
                        }
                        }
                        let conv_dim = (gdn.n_k_heads * gdn.head_dim * 2 + gdn.n_v_heads * gdn.head_dim) as i32;
                        let c_st = self.conv_states[li]
                            .as_ref()
                            .ok_or_else(|| anyhow::anyhow!("missing gdn conv state for layer {li}"))?
                            .ptr as *mut f32;
                        let s_st = self.gdn_ssm_states[li]
                            .as_ref()
                            .ok_or_else(|| anyhow::anyhow!("missing gdn ssm state for layer {li}"))?
                            .ptr as *mut f32;
                        #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
                        let mut gdn_b1_fused_q8 = false;
                        #[cfg(target_os = "macos")]
                        if b == 1
                            && !gdn.rot_o
                            && gdn.head_dim == 128
                            && gdn.d_conv == 4
                            && matches!(gdn.wo.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                        {
                            let gdn_eps = if self.cfg.arch_name.contains("qwen4") { -self.cfg.rms_eps } else { self.cfg.rms_eps };
                            let nk_arg = if gdn.v_grouped { -(gdn.n_k_heads as i32) } else { gdn.n_k_heads as i32 };
                            gdn_b1_fused_q8 = unsafe {
                                q4hc::rad_mtl_gdn_conv_recur_norm_gate_q8_b1(
                                    s,
                                    self.bcx_buf.ptr as *const f32,
                                    gdn.conv_w.ptr as *const f32,
                                    c_st,
                                    self.gdn_z_buf.ptr as *const f32,
                                    self.gdn_alpha_buf.ptr as *const f32,
                                    self.gdn_beta_buf.ptr as *const f32,
                                    gdn.ssm_a.ptr as *const f32,
                                    gdn.ssm_dt.ptr as *const f32,
                                    gdn.ssm_norm.ptr as *const f32,
                                    s_st,
                                    self.attn_out.ptr as *mut f32,
                                    self.xq_buf.ptr,
                                    nk_arg,
                                    gdn.n_v_heads as i32,
                                    gdn.head_dim as i32,
                                    gdn_eps,
                                ) == 0
                            };
                        }
                        if gdn_b1_fused_q8 {
                            gdn.wo.matmul_prequant(s, self.xq_buf.ptr, self.attn_out.ptr as *const f32, self.proj_out.ptr as *mut f32, 1)?;
                        } else {
                        let d_conv_arg = if cfg!(target_os = "macos") && kv_pos0 == 0 && gdn.d_conv == 4 && b >= 32 {
                            -4i32
                        } else {
                            gdn.d_conv as i32
                        };
                        unsafe {
                            ops_ext::rad_llm_gdn_conv_silu(s, self.bcx_buf.ptr as *const f32, gdn.conv_w.ptr as *const f32, c_st, self.gdn_qkv_conv_buf.ptr as *mut f32, conv_dim, d_conv_arg, b as i32);
                        }
                        #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
                        let mut gdn_rot_fused = false;
                        #[cfg(target_os = "macos")]
                        if gdn.rot_o && gdn.head_dim == 128 && (gdn.n_v_heads & 7) == 0 {
                            if let Some(ref h) = self.hadamard {
                                if h.block_size == 1024 && !h.signs_after {
                                    let rep = if h.gdn_v_grouped { gdn.n_v_heads / gdn.n_k_heads.max(1) } else { 1 };
                                    unsafe { ops_ext::rad_llm_gdn_recur_norm_gate_fwht(s, self.gdn_qkv_conv_buf.ptr as *const f32, self.gdn_z_buf.ptr as *const f32, self.gdn_alpha_buf.ptr as *const f32, self.gdn_beta_buf.ptr as *const f32, gdn.ssm_a.ptr as *const f32, gdn.ssm_dt.ptr as *const f32, gdn.ssm_norm.ptr as *const f32, s_st, self.attn_out.ptr as *mut f32, h.signs_ptr(gdn.wo.n_in), self.rot_buf.ptr as *mut f32, gdn.n_k_heads as i32, gdn.n_v_heads as i32, gdn.head_dim as i32, b as i32, rep as i32, self.cfg.rms_eps); }
                                    gdn_rot_fused = true;
                                }
                            }
                        }
                        if !gdn_rot_fused {
                            let gdn_eps = if self.cfg.arch_name.contains("qwen4") { -self.cfg.rms_eps } else { self.cfg.rms_eps };
                            let nk_arg = if gdn.v_grouped { -(gdn.n_k_heads as i32) } else { gdn.n_k_heads as i32 };
                            let nv_arg = if !cfg!(target_os = "macos") && !gdn.rot_o && matches!(gdn.wo.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) {
                                -(gdn.n_v_heads as i32)
                            } else {
                                gdn.n_v_heads as i32
                            };
                            unsafe { ops_ext::rad_llm_gdn_recur_norm_gate(s, self.gdn_qkv_conv_buf.ptr as *const f32, self.gdn_z_buf.ptr as *const f32, self.gdn_alpha_buf.ptr as *const f32, self.gdn_beta_buf.ptr as *const f32, gdn.ssm_a.ptr as *const f32, gdn.ssm_dt.ptr as *const f32, gdn.ssm_norm.ptr as *const f32, s_st, self.attn_out.ptr as *mut f32, nk_arg, nv_arg, gdn.head_dim as i32, b as i32, gdn_eps); }
                        }
                        let wo_in = if gdn_rot_fused {
                            self.rot_buf.ptr as *const f32
                        } else if gdn.rot_o {
                            if let Some(ref h) = self.hadamard {
                                let rep = if h.gdn_v_grouped { gdn.n_v_heads / gdn.n_k_heads.max(1) } else { 1 };
                                unsafe { ops_ext::rad_llm_fwht(s, self.attn_out.ptr as *const f32, h.signs_ptr(gdn.wo.n_in), self.rot_buf.ptr as *mut f32, gdn.wo.n_in as i32, b as i32, h.block_size as i32, h.fwd_mode(), gdn.head_dim as i32, gdn.n_k_heads as i32, rep as i32); }
                                self.rot_buf.ptr as *const f32
                            } else {
                                self.attn_out.ptr as *const f32
                            }
                        } else {
                            self.attn_out.ptr as *const f32
                        };
                        #[cfg(target_os = "macos")]
                        if b >= 512 && hc_bf16_on && self.tp_world <= 1 && self.hc.as_ref().map(|h| h.layers[li].attn.fused_inject).unwrap_or(false) {
                            unsafe { ops_ext::rad_mtl_expect_f16_out(self.proj_out.ptr); }
                        }
                        gdn.wo.matmul(s, wo_in, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                        }
                    }
                    StdAttn::Gqa(gqa) => {
                        let cap_after_last = capture_layers.as_ref().map_or(false, |c| c.iter().any(|(idx, _)| *idx == global_li + 1))
                            || self.prefill_cap.as_ref().map_or(false, |c| c.active && c.layer_ids.contains(&(global_li + 1)));
                        let skip_last_gqa = skip_tail == 2
                            && b > 1
                            && use_mask == 0
                            && self.kv_tq_bits == 0
                            && li + 1 == self.layers.len()
                            && self.looped.is_none()
                            && allreduce.is_none()
                            && self.tp_world <= 1
                            && !cap_after_last;
                        let skip_last_tail1 = skip_tail == 1
                            && b > 1
                            && use_mask == 0
                            && self.kv_tq_bits == 0
                            && li + 1 == self.layers.len()
                            && self.looped.is_none()
                            && allreduce.is_none()
                            && self.tp_world <= 1
                            && !cap_after_last
                            && !attn_rot_in
                            && !gqa.rot_o
                            && self.dsv41_mhc.is_none()
                            && layer.post_attn_norm.is_none()
                            && layer.post_ffn_norm.is_none()
                            && matches!(layer.ffn, StdFfn::MoeStacked(_) | StdFfn::Dense(_));
                        if skip_last_gqa || skip_last_tail1 {
                            if use_gqa_f32_direct_q4_matmul(
                                b,
                                hc_attn_q8_ready,
                                Self::swa_ring_supported(),
                                gqa.wk.fmt == LinearFormat::Q4_0 && gqa.wv.fmt == LinearFormat::Q4_0,
                            ) {
                                gqa.wk.matmul(s, attn_x_ptr, self.xq_buf.ptr, self.k_buf.ptr as *mut f32, b)?;
                                gqa.wv.matmul(s, attn_x_ptr, self.xq_buf.ptr, self.v_buf.ptr as *mut f32, b)?;
                            } else {
                                gqa.wk.matmul_prequant(s, self.xq_buf.ptr, attn_x_ptr, self.k_buf.ptr as *mut f32, b)?;
                                gqa.wv.matmul_prequant(s, self.xq_buf.ptr, attn_x_ptr, self.v_buf.ptr as *mut f32, b)?;
                            }
                            if layer_swa == 0 {
                                if let Some(ref qsa) = self.qsa {
                                    qsa.run_prep_k_only(s, li, kv_idx, self.xq_buf.ptr, attn_x_ptr, self.d_pos.ptr as *const i32, self.d_kv_pos.ptr as *const i32, b, layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset)?;
                                }
                            }
                            let qn_ptr = layer.q_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                            let kn_ptr = layer.k_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                            unsafe {
                                ops_ext::rad_llm_qk_norm_rope_kv(
                                    s,
                                    self.q_buf.ptr as *mut f32,
                                    self.k_buf.ptr as *mut f32,
                                    self.v_buf.ptr as *const f32,
                                    qn_ptr,
                                    kn_ptr,
                                    self.kv[kv_idx].k.ptr as *mut u16,
                                    self.kv[kv_idx].v.ptr as *mut u16,
                                    self.d_pos.ptr as *const i32,
                                    self.d_kv_pos.ptr as *const i32,
                                    b as i32,
                                    self.cfg.n_head as i32,
                                    self.cfg.n_head_kv as i32,
                                    self.cfg.head_dim as i32,
                                    layer_rope_dim,
                                    self.max_ctx as i32,
                                    layer_theta,
                                    self.cfg.rms_eps,
                                    layer_neox,
                                    self.cfg.norm_weight_offset,
                                    1,
                                );
                            }
                            if skip_last_gqa {
                                if let Some(ref hc) = self.hc {
                                    hc.clear_prefill_bf16(s);
                                }
                                return Ok(());
                            }
                            let last_x = unsafe { (self.norm_buf.ptr as *const f32).add((b - 1) * self.cfg.n_embd) };
                            if attn_needs_q8 {
                                unsafe { ops::rad_quantize_q8_1(s, last_x, self.xq_buf.ptr, n_embd, 1); }
                            }
                            let q_proj_dst1 = if gqa.q_has_gate { self.q_full_buf.ptr as *mut f32 } else { self.q_buf.ptr as *mut f32 };
                            gqa.wq.matmul_prequant(s, self.xq_buf.ptr, last_x, q_proj_dst1, 1)?;
                            if gqa.q_has_gate {
                                unsafe {
                                    ops_ext::rad_llm_q_gate_split(s, self.q_full_buf.ptr as *const f32, self.q_buf.ptr as *mut f32, self.head_gate_buf.ptr as *mut f32, self.cfg.n_head as i32, self.cfg.head_dim as i32, 1);
                                }
                            }
                            if let Some(ref ag) = gqa.attn_gate {
                                ag.matmul_prequant(s, self.xq_buf.ptr, last_x, self.head_gate_buf.ptr as *mut f32, 1)?;
                            }
                            let last_dpos = unsafe { (self.d_pos.ptr as *const i32).add(b - 1) };
                            let last_dkv = unsafe { (self.d_kv_pos.ptr as *const i32).add(b - 1) };
                            let qsa_r1 = if layer_swa == 0 {
                                if let Some(ref qsa) = self.qsa {
                                    if kv_pos0 + b <= qsa.top_k_blocks * qsa.kpool {
                                        qsa.run_prep_k_only(s, li, kv_idx, self.xq_buf.ptr, last_x, last_dpos, last_dkv, 1, layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset)?;
                                        false
                                    } else {
                                        qsa.run_prep_and_select(s, li, kv_idx, self.xq_buf.ptr, last_x, last_dpos, last_dkv, std::ptr::null(), (kv_pos0 + b - 1) as i32, 1, layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset, false)?
                                    }
                                } else { false }
                            } else { false };
                            unsafe {
                                ops_ext::rad_llm_qk_norm_rope_kv(
                                    s,
                                    self.q_buf.ptr as *mut f32,
                                    self.k_buf.ptr as *mut f32,
                                    self.v_buf.ptr as *const f32,
                                    qn_ptr,
                                    kn_ptr,
                                    self.kv[kv_idx].k.ptr as *mut u16,
                                    self.kv[kv_idx].v.ptr as *mut u16,
                                    last_dpos,
                                    last_dkv,
                                    1,
                                    self.cfg.n_head as i32,
                                    0,
                                    self.cfg.head_dim as i32,
                                    layer_rope_dim,
                                    self.max_ctx as i32,
                                    layer_theta,
                                    self.cfg.rms_eps,
                                    layer_neox,
                                    self.cfg.norm_weight_offset,
                                    0,
                                );
                            }
                            let sparse_done = qsa_r1 && self.qsa.as_ref().map(|qsa| qsa.run_sparse_f16_ctx(s, self.q_buf.ptr as *const f32, self.kv[kv_idx].k.ptr as *const u16, self.kv[kv_idx].v.ptr as *const u16, std::ptr::null(), self.attn_out.ptr as *mut f32, std::ptr::null(), (kv_pos0 + b - 1) as i32, 1, self.cfg.n_head as i32, self.cfg.n_head_kv as i32, self.cfg.head_dim as i32, self.max_ctx, self.cfg.attn_logit_softcap, false)).unwrap_or(false);
                            if !sparse_done {
                                unsafe {
                                    ops_ext::rad_llm_gqa_decode(s, self.q_buf.ptr as *const f32, self.kv[kv_idx].k.ptr as *const u16, self.kv[kv_idx].v.ptr as *const u16, self.attn_out.ptr as *mut f32, (kv_pos0 + b) as i32, self.cfg.n_head as i32, self.cfg.n_head_kv as i32, self.cfg.head_dim as i32, self.max_ctx as i32, layer_swa, self.cfg.attn_logit_softcap);
                                }
                            }
                            if gqa.q_has_gate {
                                unsafe { ops_ext::rad_llm_elem_gate_mul(s, self.attn_out.ptr as *mut f32, self.head_gate_buf.ptr as *const f32, (self.cfg.n_head * self.cfg.head_dim) as i32, 1); }
                            } else if let Some(ref ag) = gqa.attn_gate {
                                if ag.n_out == self.cfg.n_head * self.cfg.head_dim {
                                    unsafe { ops_ext::rad_llm_elem_gate_mul(s, self.attn_out.ptr as *mut f32, self.head_gate_buf.ptr as *const f32, (self.cfg.n_head * self.cfg.head_dim) as i32, 1); }
                                } else {
                                    unsafe { ops_ext::rad_llm_head_gate_mul(s, self.attn_out.ptr as *mut f32, self.head_gate_buf.ptr as *const f32, self.xq_buf.ptr, self.cfg.n_head as i32, self.cfg.head_dim as i32, 1, 0); }
                                }
                            }
                            gqa.wo.matmul(s, self.attn_out.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, 1)?;
                            if let Some(ref hc) = self.hc {
                                unsafe {
                                    rad_hip::hipMemcpyAsync(hc.streams.ptr, (hc.streams.ptr as *const f32).add((b - 1) * hc.hc_dim) as *const core::ffi::c_void, hc.hc_dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                                    rad_hip::hipMemcpyAsync(hc.inject_g_buf.ptr, (hc.inject_g_buf.ptr as *const f32).add((b - 1) * hc.hc_mult) as *const core::ffi::c_void, hc.hc_mult * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                                }
                                let ffn_q1 = hc.post_attn_pre_ffn_opt(s, li, &self.proj_out, &mut self.norm_buf, self.xq_buf.ptr, 1, self.cfg.rms_eps, self.cfg.norm_weight_offset, true, false)?;
                                match &layer.ffn {
                                    StdFfn::MoeStacked(moe) => {
                                        let sc = self.stacked_moe_scratch.as_ref().ok_or_else(|| anyhow::anyhow!("missing stacked moe scratch"))?;
                                        let dst_r = if moe.shared.is_some() { &self.moe_accum } else { &self.proj_out };
                                        q4hc::run_stacked_moe_routed(s, moe, sc, &self.cfg, &self.norm_buf, &self.xq_buf, &self.router_logits, dst_r, 1, act_i, ffn_q1)?;
                                        if let Some(ref sh) = moe.shared {
                                            Self::run_dense_mlp_on(s, sh, self.hadamard.as_ref(), self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.rot_buf.ptr as *mut f32, self.gate_buf.ptr as *mut f32, self.up_buf.ptr as *mut f32, self.act_buf.ptr as *mut f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, 1, act_i)?;
                                            if let Some(ref sg) = moe.shared_gate {
                                                q4hc::apply_shared_expert_gate_dev(s, &self.norm_buf, sg, &mut self.proj_out, self.cfg.n_embd, 1)?;
                                            }
                                            unsafe { ops_ext::rad_llm_res_add_batch(s, self.proj_out.ptr as *mut f32, self.moe_accum.ptr as *const f32, n_embd, 1); }
                                        }
                                    }
                                    StdFfn::Dense(mlp) => {
                                        Self::run_dense_mlp_on(s, mlp, self.hadamard.as_ref(), self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.rot_buf.ptr as *mut f32, self.gate_buf.ptr as *mut f32, self.up_buf.ptr as *mut f32, self.act_buf.ptr as *mut f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, 1, act_i)?;
                                    }
                                    _ => {}
                                }
                                hc.post_sublayer(s, li, true, &self.proj_out, 1)?;
                                if self.has_lm_head {
                                    hc.collapse_to_out(s, &mut self.cur, self.xq_buf.ptr, 1, self.cfg.rms_eps, self.cfg.norm_weight_offset, false)?;
                                }
                                hc.clear_prefill_bf16(s);
                            } else {
                                unsafe {
                                    rad_hip::hipMemcpyAsync(self.cur.ptr, (self.cur.ptr as *const f32).add((b - 1) * self.cfg.n_embd) as *const core::ffi::c_void, self.cfg.n_embd * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                                    ops_ext::rad_llm_post_res_rmsnorm_q8(s, self.cur.ptr as *mut f32, self.proj_out.ptr as *const f32, std::ptr::null(), layer.ffn_norm.ptr as *const f32, self.norm_buf.ptr as *mut f32, self.xq_buf.ptr, n_embd, 1, self.cfg.rms_eps, self.cfg.norm_weight_offset, 1);
                                }
                                match &layer.ffn {
                                    StdFfn::MoeStacked(moe) => {
                                        let sc = self.stacked_moe_scratch.as_ref().ok_or_else(|| anyhow::anyhow!("missing stacked moe scratch"))?;
                                        let dst_r = if moe.shared.is_some() { &self.moe_accum } else { &self.proj_out };
                                        q4hc::run_stacked_moe_routed(s, moe, sc, &self.cfg, &self.norm_buf, &self.xq_buf, &self.router_logits, dst_r, 1, act_i, true)?;
                                        if let Some(ref sh) = moe.shared {
                                            Self::run_dense_mlp_on(s, sh, self.hadamard.as_ref(), self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.rot_buf.ptr as *mut f32, self.gate_buf.ptr as *mut f32, self.up_buf.ptr as *mut f32, self.act_buf.ptr as *mut f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, 1, act_i)?;
                                            if let Some(ref sg) = moe.shared_gate {
                                                q4hc::apply_shared_expert_gate_dev(s, &self.norm_buf, sg, &mut self.proj_out, self.cfg.n_embd, 1)?;
                                            }
                                            unsafe { ops_ext::rad_llm_res_add_batch(s, self.proj_out.ptr as *mut f32, self.moe_accum.ptr as *const f32, n_embd, 1); }
                                        }
                                    }
                                    StdFfn::Dense(mlp) => {
                                        Self::run_dense_mlp_on(s, mlp, self.hadamard.as_ref(), self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.rot_buf.ptr as *mut f32, self.gate_buf.ptr as *mut f32, self.up_buf.ptr as *mut f32, self.act_buf.ptr as *mut f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, 1, act_i)?;
                                    }
                                    _ => {}
                                }
                                unsafe { ops_ext::rad_llm_res_add_batch(s, self.cur.ptr as *mut f32, self.proj_out.ptr as *const f32, n_embd, 1); }
                            }
                            if self.has_lm_head {
                                unsafe {
                                    rad_hip::hipMemcpyAsync((self.cur.ptr as *mut f32).add((b - 1) * self.cfg.n_embd) as *mut core::ffi::c_void, self.cur.ptr, self.cfg.n_embd * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                                }
                            }
                            return Ok(());
                        }
                        let q_proj_dst = if gqa.q_has_gate {
                            self.q_full_buf.ptr as *mut f32
                        } else {
                            self.q_buf.ptr as *mut f32
                        };
                        #[cfg(target_os = "macos")]
                        let qsa_conc = b >= 17 && use_mask == 0 && layer_swa == 0 && self.qsa.is_some();
                        #[cfg(target_os = "macos")]
                        if qsa_conc {
                            unsafe { q4hc::rad_mtl_concurrent_enter(s); }
                        }
                        #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
                        let mut attn_gate_done = false;
                        #[cfg(target_os = "macos")]
                        if !gqa.q_has_gate
                            && gqa.wq.fmt == LinearFormat::Q4_0
                            && gqa.wk.fmt == LinearFormat::Q4_0
                            && gqa.wv.fmt == LinearFormat::Q4_0
                            && gqa.wq.bias.is_none()
                            && gqa.wk.bias.is_none()
                            && gqa.wv.bias.is_none()
                        {
                            if let Some(ref ag) = gqa.attn_gate {
                                if ag.fmt == LinearFormat::Q4_0 && ag.bias.is_none() && ag.n_in == gqa.wq.n_in {
                                    if b == 1 {
                                        attn_gate_done = unsafe {
                                            ops_ext::rad_llm_qkvg_q4_b1(
                                                s,
                                                gqa.wq.w.ptr as *const u8,
                                                gqa.wk.w.ptr as *const u8,
                                                gqa.wv.w.ptr as *const u8,
                                                ag.w.ptr as *const u8,
                                                self.xq_buf.ptr,
                                                q_proj_dst,
                                                self.k_buf.ptr as *mut f32,
                                                self.v_buf.ptr as *mut f32,
                                                self.head_gate_buf.ptr as *mut f32,
                                                gqa.wq.n_out as i32,
                                                gqa.wk.n_out as i32,
                                                ag.n_out as i32,
                                                gqa.wq.n_in as i32,
                                            ) == 0
                                        };
                                    } else if b >= 2 && b <= 64 {
                                        attn_gate_done = unsafe {
                                            ops_ext::rad_llm_qkvg_q4_b4(
                                                s,
                                                gqa.wq.w.ptr as *const u8,
                                                gqa.wk.w.ptr as *const u8,
                                                gqa.wv.w.ptr as *const u8,
                                                ag.w.ptr as *const u8,
                                                self.xq_buf.ptr,
                                                q_proj_dst,
                                                self.k_buf.ptr as *mut f32,
                                                self.v_buf.ptr as *mut f32,
                                                self.head_gate_buf.ptr as *mut f32,
                                                gqa.wq.n_out as i32,
                                                gqa.wk.n_out as i32,
                                                ag.n_out as i32,
                                                gqa.wq.n_in as i32,
                                                b as i32,
                                            ) == 0
                                        };
                                    }
                                }
                            }
                        }
                        if attn_gate_done {
                        } else if b == 1
                            && gqa.wq.fmt == LinearFormat::Q4_0
                            && gqa.wk.fmt == LinearFormat::Q4_0
                            && gqa.wv.fmt == LinearFormat::Q4_0
                            && gqa.wq.bias.is_none()
                            && gqa.wk.bias.is_none()
                            && gqa.wv.bias.is_none()
                        {
                            unsafe {
                                ops_ext::rad_llm_qkv_b1(
                                    s,
                                    gqa.wq.w.ptr as *const u8,
                                    gqa.wk.w.ptr as *const u8,
                                    gqa.wv.w.ptr as *const u8,
                                    self.xq_buf.ptr,
                                    q_proj_dst,
                                    self.k_buf.ptr as *mut f32,
                                    self.v_buf.ptr as *mut f32,
                                    gqa.wq.n_out as i32,
                                    gqa.wk.n_out as i32,
                                    gqa.wq.n_in as i32,
                                );
                            }
                        } else if b == 1
                            && gqa.wq.fmt == LinearFormat::Q2_0
                            && gqa.wk.fmt == LinearFormat::Q2_0
                            && gqa.wv.fmt == LinearFormat::Q2_0
                            && gqa.wq.bias.is_none()
                            && gqa.wk.bias.is_none()
                            && gqa.wv.bias.is_none()
                            && (gqa.wq.n_in & 63) == 0
                        {
                            unsafe {
                                ops_ext::rad_llm_qkv_q2_0_b1(
                                    s,
                                    gqa.wq.w.ptr as *const u8,
                                    gqa.wk.w.ptr as *const u8,
                                    gqa.wv.w.ptr as *const u8,
                                    attn_x_ptr,
                                    q_proj_dst,
                                    self.k_buf.ptr as *mut f32,
                                    self.v_buf.ptr as *mut f32,
                                    gqa.wq.n_out as i32,
                                    gqa.wk.n_out as i32,
                                    gqa.wq.n_in as i32,
                                );
                            }
                        } else {
                            let max_qkv_b = 64;
                            let min_qkv_b = if gqa.wq.fmt == LinearFormat::Q8_0 { 1 } else { 2 };
                            let mut qkv_done = false;
                            if b >= min_qkv_b && b <= max_qkv_b && matches!(gqa.wq.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && gqa.wq.fmt == gqa.wk.fmt && gqa.wq.fmt == gqa.wv.fmt && gqa.wq.bias.is_none() && gqa.wk.bias.is_none() && gqa.wv.bias.is_none() {
                                let k_arg = if gqa.wq.fmt == LinearFormat::Q8_0 { -(gqa.wq.n_in as i32) } else { gqa.wq.n_in as i32 };
                                qkv_done = unsafe { ops_ext::rad_llm_qkv_q4_b4(s, gqa.wq.w.ptr as *const u8, gqa.wk.w.ptr as *const u8, gqa.wv.w.ptr as *const u8, self.xq_buf.ptr, q_proj_dst, self.k_buf.ptr as *mut f32, self.v_buf.ptr as *mut f32, gqa.wq.n_out as i32, gqa.wk.n_out as i32, k_arg, b as i32) == 0 };
                            }
                            if !qkv_done {
                                #[cfg(target_os = "macos")]
                                if b >= 512 && gqa.q_has_gate {
                                    unsafe { ops_ext::rad_mtl_expect_f16_out(q_proj_dst as *const core::ffi::c_void); }
                                }
                                if use_gqa_f32_direct_q4_matmul(
                                    b,
                                    hc_attn_q8_ready,
                                    Self::swa_ring_supported(),
                                    gqa.wq.fmt == LinearFormat::Q4_0
                                        && gqa.wk.fmt == LinearFormat::Q4_0
                                        && gqa.wv.fmt == LinearFormat::Q4_0,
                                ) {
                                    gqa.wq.matmul(s, attn_x_ptr, self.xq_buf.ptr, q_proj_dst, b)?;
                                    gqa.wk.matmul(s, attn_x_ptr, self.xq_buf.ptr, self.k_buf.ptr as *mut f32, b)?;
                                    gqa.wv.matmul(s, attn_x_ptr, self.xq_buf.ptr, self.v_buf.ptr as *mut f32, b)?;
                                } else {
                                    #[cfg(target_os = "macos")]
                                    let qkv_conc = b >= 65;
                                    #[cfg(target_os = "macos")]
                                    if qkv_conc {
                                        unsafe { q4hc::rad_mtl_concurrent_enter(s); }
                                    }
                                    gqa.wq.matmul_prequant(s, self.xq_buf.ptr, attn_x_ptr, q_proj_dst, b)?;
                                    #[cfg(target_os = "macos")]
                                    if qkv_conc {
                                        unsafe { q4hc::rad_mtl_next_no_barrier(s); }
                                    }
                                    gqa.wk.matmul_prequant(s, self.xq_buf.ptr, attn_x_ptr, self.k_buf.ptr as *mut f32, b)?;
                                    #[cfg(target_os = "macos")]
                                    if qkv_conc {
                                        unsafe { q4hc::rad_mtl_next_no_barrier(s); }
                                    }
                                    gqa.wv.matmul_prequant(s, self.xq_buf.ptr, attn_x_ptr, self.v_buf.ptr as *mut f32, b)?;
                                    #[cfg(target_os = "macos")]
                                    if qkv_conc {
                                        unsafe { q4hc::rad_mtl_concurrent_leave(s); }
                                    }
                                }
                            }
                        }
                        let q_gate_fp8_fuse = !cfg!(target_os = "macos")
                            && b >= 256
                            && !gqa.rot_o
                            && self.cfg.head_dim == 256
                            && self.cfg.n_head * self.cfg.head_dim == 4096
                            && matches!(gqa.wo.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
                        if gqa.q_has_gate {
                            unsafe {
                                ops_ext::rad_llm_q_gate_split(
                                    s,
                                    self.q_full_buf.ptr as *const f32,
                                    self.q_buf.ptr as *mut f32,
                                    if q_gate_fp8_fuse { std::ptr::null_mut() } else { self.head_gate_buf.ptr as *mut f32 },
                                    self.cfg.n_head as i32,
                                    self.cfg.head_dim as i32,
                                    b as i32,
                                );
                            }
                        }
                        if !attn_gate_done {
                            if let Some(ref ag) = gqa.attn_gate {
                                if use_gqa_f32_direct_q4_matmul(
                                    b,
                                    hc_attn_q8_ready,
                                    Self::swa_ring_supported(),
                                    !gqa.rot_in && ag.fmt == LinearFormat::Q4_0,
                                ) {
                                    ag.matmul(s, attn_x_ptr, self.xq_buf.ptr, self.head_gate_buf.ptr as *mut f32, b)?;
                                } else {
                                    ag.matmul_prequant(s, self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.head_gate_buf.ptr as *mut f32, b)?;
                                }
                            }
                        }
                        let qn_ptr = layer.q_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                        let kn_ptr = layer.k_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                        let qsa_ready = if use_mask == 0 && layer_swa == 0 {
                            if let Some(ref qsa) = self.qsa {
                                #[cfg(target_os = "macos")]
                                if qsa_conc {
                                    unsafe { q4hc::rad_mtl_next_no_barrier(s); }
                                }
                                let short_qsa = !(is_decode && self.graph_capturing) && (kv_pos0 + b <= qsa.top_k_blocks * qsa.kpool);
                                if short_qsa {
                                    qsa.run_prep_k_only(s, li, kv_idx, self.xq_buf.ptr, attn_x_ptr, self.d_pos.ptr as *const i32, self.d_kv_pos.ptr as *const i32, b, layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset)?;
                                    false
                                } else {
                                    let d_p0 = if is_decode && self.graph_capturing { self.d_kv_pos.ptr as *const i32 } else { std::ptr::null() };
                                    qsa.run_prep_and_select(s, li, kv_idx, self.xq_buf.ptr, attn_x_ptr, self.d_pos.ptr as *const i32, self.d_kv_pos.ptr as *const i32, d_p0, kv_pos0 as i32, b, layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset, false)?
                                }
                            } else { false }
                        } else { false };
                        #[cfg(target_os = "macos")]
                        if qsa_conc {
                            unsafe { q4hc::rad_mtl_concurrent_leave(s); }
                        }
                        let mut wo_q8_ready = false;
                        self.run_kv_store_and_attn(
                            s,
                            kv_idx,
                            qn_ptr,
                            kn_ptr,
                            b,
                            kv_pos0,
                            layer_rope_dim,
                            layer_theta,
                            layer_neox,
                            layer_swa,
                            use_mask,
                            is_decode,
                            qsa_ready,
                        );
                        unsafe {
                            #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
                            let mut gqa_rot_fused = false;
                            if gqa.q_has_gate {
                                #[cfg(target_os = "macos")]
                                if gqa.rot_o && (gqa.wo.n_in & 1023) == 0 && gqa.wo.n_in == self.cfg.n_head * self.cfg.head_dim {
                                    if let Some(ref h) = self.hadamard {
                                        if h.block_size == 1024 && !h.signs_after {
                                            ops_ext::rad_llm_elem_gate_mul_fwht(s, self.attn_out.ptr as *const f32, self.head_gate_buf.ptr as *const f32, h.signs_ptr(gqa.wo.n_in), self.rot_buf.ptr as *mut f32, gqa.wo.n_in as i32, b as i32);
                                            gqa_rot_fused = true;
                                        }
                                    }
                                }
                                if !gqa_rot_fused {
                                    if q_gate_fp8_fuse {
                                        let rc = ops_ext::rad_llm_elem_gate_mul(s, self.attn_out.ptr as *mut f32, self.q_full_buf.ptr as *const f32, -((self.cfg.n_head * self.cfg.head_dim) as i32), b as i32);
                                        if rc != 0 {
                                            ops_ext::rad_llm_q_gate_split(s, self.q_full_buf.ptr as *const f32, self.q_buf.ptr as *mut f32, self.head_gate_buf.ptr as *mut f32, self.cfg.n_head as i32, self.cfg.head_dim as i32, b as i32);
                                            ops_ext::rad_llm_elem_gate_mul(s, self.attn_out.ptr as *mut f32, self.head_gate_buf.ptr as *const f32, (self.cfg.n_head * self.cfg.head_dim) as i32, b as i32);
                                        }
                                    } else {
                                        let gate_b = gqa_elem_gate_batch_arg(
                                            cfg!(target_os = "macos"),
                                            b,
                                            gqa.rot_o,
                                            matches!(gqa.wo.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0),
                                            !gqa.wo.lora.is_empty(),
                                            self.cfg.n_head * self.cfg.head_dim,
                                        );
                                        ops_ext::rad_llm_elem_gate_mul(s, self.attn_out.ptr as *mut f32, self.head_gate_buf.ptr as *const f32, (self.cfg.n_head * self.cfg.head_dim) as i32, gate_b);
                                    }
                                }
                            } else if let Some(ref ag) = gqa.attn_gate {
                                if ag.n_out == self.cfg.n_head * self.cfg.head_dim {
                                    #[cfg(target_os = "macos")]
                                    if !gqa.rot_o && gqa.wo.lora.is_empty() && matches!(gqa.wo.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) {
                                        wo_q8_ready = ops_ext::rad_llm_elem_gate_mul_q8(
                                            s,
                                            self.attn_out.ptr as *const f32,
                                            self.head_gate_buf.ptr as *const f32,
                                            self.xq_buf.ptr,
                                            (self.cfg.n_head * self.cfg.head_dim) as i32,
                                            b as i32,
                                        ) == 0;
                                    }
                                    if !wo_q8_ready {
                                        let gate_b = gqa_elem_gate_batch_arg(
                                            cfg!(target_os = "macos"),
                                            b,
                                            gqa.rot_o,
                                            matches!(gqa.wo.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0),
                                            !gqa.wo.lora.is_empty(),
                                            self.cfg.n_head * self.cfg.head_dim,
                                        );
                                        ops_ext::rad_llm_elem_gate_mul(s, self.attn_out.ptr as *mut f32, self.head_gate_buf.ptr as *const f32, (self.cfg.n_head * self.cfg.head_dim) as i32, gate_b);
                                    }
                                } else {
                                    let hg_q8 = if b == 1 && !gqa.rot_o && matches!(gqa.wo.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && ((self.cfg.n_head * self.cfg.head_dim) & 31) == 0 {
                                        1
                                    } else if !cfg!(target_os = "macos") && b >= 65 && !gqa.rot_o && matches!(gqa.wo.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && ((self.cfg.n_head * self.cfg.head_dim) & 63) == 0 {
                                        4
                                    } else {
                                        0
                                    };
                                    ops_ext::rad_llm_head_gate_mul(s, self.attn_out.ptr as *mut f32, self.head_gate_buf.ptr as *const f32, self.xq_buf.ptr, self.cfg.n_head as i32, self.cfg.head_dim as i32, b as i32, hg_q8);
                                    wo_q8_ready = hg_q8 == 1;
                                }
                            }
                            if gqa_rot_fused {
                                gqa.wo.matmul(s, self.rot_buf.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                                wo_q8_ready = true;
                            }
                        }
                        if wo_q8_ready && gqa.q_has_gate {
                        } else if wo_q8_ready {
                            gqa.wo.matmul_prequant(s, self.xq_buf.ptr, self.attn_out.ptr as *const f32, self.proj_out.ptr as *mut f32, b)?;
                        } else if gqa.rot_o {
                            if let Some(ref h) = self.hadamard {
                                unsafe {
                                    ops_ext::rad_llm_fwht(
                                        s,
                                        self.attn_out.ptr as *const f32,
                                        h.signs_ptr(gqa.wo.n_in),
                                        self.rot_buf.ptr as *mut f32,
                                        gqa.wo.n_in as i32,
                                        b as i32,
                                        h.block_size as i32,
                                        h.fwd_mode(),
                                        0,
                                        0,
                                        0,
                                    );
                                }
                                gqa.wo.matmul(s, self.rot_buf.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                            } else {
                                gqa.wo.matmul(s, self.attn_out.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                            }
                        } else {
                            gqa.wo.matmul(s, self.attn_out.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                        }
                    }
                    StdAttn::Mla(mla_a) => {
                        mla::mla_project_qkv(
                            s,
                            mla_a,
                            self.norm_buf.ptr as *const f32,
                            self.xq_buf.ptr,
                            self.q_buf.ptr as *mut f32,
                            self.k_buf.ptr as *mut f32,
                            self.v_buf.ptr as *mut f32,
                            b,
                            self.cfg.n_head,
                            self.cfg.rms_eps,
                        )?;
                        let qn_ptr = layer.q_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                        let kn_ptr = layer.k_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                        self.run_kv_store_and_attn(
                            s,
                            kv_idx,
                            qn_ptr,
                            kn_ptr,
                            b,
                            kv_pos0,
                            layer_rope_dim,
                            layer_theta,
                            layer_neox,
                            layer_swa,
                            use_mask,
                            is_decode,
                            false,
                        );
                        mla_a.wo.matmul(s, self.attn_out.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                    }
                    StdAttn::Dsv41(dsv_a) => {
                        let dsv_mhc = self
                            .dsv41_mhc
                            .as_ref()
                            .ok_or_else(|| anyhow::anyhow!("missing dsv41 mhc state"))?;
                        dsv41::run_dsv41_attn(
                            s,
                            &self.cfg,
                            dsv_mhc,
                            dsv_a,
                            global_li,
                            &self.norm_buf,
                            &self.xq_buf,
                            &self.q_buf,
                            &self.k_buf,
                            &self.attn_out,
                            &self.proj_out,
                            b,
                            kv_pos0,
                        )?;
                    }
                }
                if let Some(ref mut ar) = allreduce { Self::allreduce_proj_out(s, &mut self.proj_out, &mut self.ar_host_buf, b * self.cfg.n_embd, (global_li * 2) as u32, *ar)?; } else if self.tp_world > 1 { self.maybe_tp_allreduce(s, self.proj_out.ptr as *mut f32, b * self.cfg.n_embd, (global_li * 2) as u32)?; }
                let pan_ptr = layer.post_attn_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                let ffn_needs_q8 = match &layer.ffn {
                    StdFfn::Dense(mlp) => matches!(mlp.w_gate.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0),
                    StdFfn::Moe(_) | StdFfn::MoeStacked(_) => false,
                };
                let ffn_rot_in = matches!(&layer.ffn, StdFfn::Dense(mlp) if mlp.rot_in);
                let ffn_direct_fp8 = !cfg!(target_os = "macos")
                    && b >= 65
                    && Self::swa_ring_supported()
                    && self.hc.is_none()
                    && self.dsv41_mhc.is_none()
                    && !ffn_rot_in
                    && act_i != 2
                    && act_i != 4
                    && (n_embd & 63) == 0
                    && matches!(&layer.ffn, StdFfn::Dense(mlp) if !mlp.rot_down
                        && mlp.w_gate.fmt == LinearFormat::Q4_0
                        && mlp.w_up.fmt == LinearFormat::Q4_0
                        && mlp.w_gate.bias.is_none()
                        && mlp.w_up.bias.is_none()
                        && mlp.w_gate.lora.is_empty()
                        && mlp.w_up.lora.is_empty()
                        && (mlp.w_gate.n_out & 31) == 0
                        && (mlp.w_gate.n_in & 63) == 0);
                let ffn_fuse_q8 = if (b == 1 || (cfg!(target_os = "macos") && self.hc.is_none() && self.dsv41_mhc.is_none())) && ffn_needs_q8 && !ffn_rot_in && (n_embd & 31) == 0 { 1 } else { 0 };
                #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
                let mut ffn_rot_done = false;
                #[cfg(target_os = "macos")]
                if b <= 32 && ffn_rot_in && ffn_fuse_q8 == 0 && (n_embd & 1023) == 0 && n_embd <= 8192 {
                    if let Some(ref h) = self.hadamard {
                        if h.block_size == 1024 && !h.signs_after {
                            unsafe { ops_ext::rad_llm_post_res_rmsnorm_fwht(s, self.cur.ptr as *mut f32, self.proj_out.ptr as *const f32, pan_ptr, layer.ffn_norm.ptr as *const f32, h.signs_ptr(self.cfg.n_embd), self.norm_buf.ptr as *mut f32, self.rot_buf.ptr as *mut f32, n_embd, b as i32, self.cfg.rms_eps, self.cfg.norm_weight_offset, 0); }
                            ffn_rot_done = true;
                        }
                    }
                }
                let mut hc_ffn_q8_ready = false;
                let want_ffn_q8 = ffn_needs_q8 || matches!(layer.ffn, StdFfn::MoeStacked(_));
                if let Some(ref dsv_mhc) = self.dsv41_mhc {
                    dsv_mhc.post_attn_pre_ffn(s, li, &self.proj_out, &layer.ffn_norm, &self.norm_buf, self.xq_buf.ptr, b, self.cfg.rms_eps)?;
                } else if let Some(ref mut hc) = self.hc {
                    #[cfg(target_os = "macos")]
                    {
                        let next_need_cap = !use_block_input_tap
                            && (capture_layers.as_ref().map_or(false, |c| c.iter().any(|(idx, _)| *idx == global_li + 1))
                                || self.prefill_cap.as_ref().map_or(false, |c| c.active && c.layer_ids.contains(&(global_li + 1))));
                        let is_compact_nax = unsafe { ops_ext::rad_mtl_is_compact_nax() != 0 };
                        let moe_ok = matches!(&layer.ffn, StdFfn::MoeStacked(m) if m.ssd_stream.is_none() && m.gguf_iq_types.is_none() && m.shared_gate.is_some());
                        if mtl_hc_pre_ffn_can_skip_f32(
                            hc_bf16_on,
                            b,
                            self.cfg.n_embd,
                            ffn_rot_in,
                            self.tp_world,
                            self.looped.is_some(),
                            layer.post_ffn_norm.is_some(),
                            li + 1 < self.layers.len(),
                            self.ple.as_ref().map_or(false, |p| p.layer_slot_idx(global_li + 1).is_some()),
                            next_need_cap,
                            is_compact_nax,
                            moe_ok,
                        ) {
                            unsafe { ops_ext::rad_mtl_expect_f16_out(self.norm_buf.ptr); }
                        }
                    }
                    let ffn_skip_f32 = b >= 1024 && !ffn_rot_in && matches!(&layer.ffn, StdFfn::MoeStacked(m) if m.shared_gate.is_some() && m.w_gate_s2.is_some());
                    hc_ffn_q8_ready = hc.post_attn_pre_ffn_opt(s, li, &self.proj_out, &mut self.norm_buf, self.xq_buf.ptr, b, self.cfg.rms_eps, self.cfg.norm_weight_offset, want_ffn_q8 && !ffn_rot_in, ffn_skip_f32)?;
                } else if !ffn_rot_done {
                    let ffn_norm_flags = if ffn_direct_fp8 { 4 | 8 } else { ffn_fuse_q8 };
                    unsafe { ops_ext::rad_llm_post_res_rmsnorm_q8(s, self.cur.ptr as *mut f32, self.proj_out.ptr as *const f32, pan_ptr, layer.ffn_norm.ptr as *const f32, self.norm_buf.ptr as *mut f32, self.xq_buf.ptr, n_embd, b as i32, self.cfg.rms_eps, self.cfg.norm_weight_offset, ffn_norm_flags | self.post_norm_flag()); }
                }
                ffn_q8_ready = if self.dsv41_mhc.is_some() {
                    false
                } else if self.hc.is_some() {
                    hc_ffn_q8_ready
                } else {
                    !ffn_needs_q8 || ffn_fuse_q8 != 0 || ffn_direct_fp8
                };
                ffn_rot_fused = ffn_rot_done;
            }

            let mut hc_post_ffn_done = false;
            match &self.layers[li].ffn {
                StdFfn::Dense(mlp) => {
                    #[cfg(target_os = "macos")]
                    let mut ane_handled = false;
                    #[cfg(target_os = "macos")]
                    if b >= 64
                        && !mlp.rot_in
                        && !mlp.rot_down
                        && mlp.w_gate.bias.is_none()
                        && mlp.w_up.bias.is_none()
                        && mlp.w_down.bias.is_none()
                        && mlp.w_gate.fmt == mlp.w_up.fmt
                        && mlp.w_gate.fmt == mlp.w_down.fmt
                    {
                        let fc = match mlp.w_gate.fmt {
                            LinearFormat::Q4_0 => 0,
                            LinearFormat::Q8_0 => 1,
                            LinearFormat::Q2_0 => 2,
                            LinearFormat::Bf16 => 3,
                            LinearFormat::F32 => 4,
                            _ => -1,
                        };
                        let n_ff_i = mlp.w_gate.n_out as i32;
                        let b_ane = if fc >= 0 {
                            unsafe { ops_ext::rad_ane_llm_ffn_split(n_embd, n_ff_i, b as i32, fc, act_i) as usize }
                        } else {
                            0
                        };
                        if b_ane > 0 && b_ane <= b {
                            unsafe { rad_hip::hipStreamSynchronize(s) };
                            let b_gpu = b - b_ane;
                            if b_gpu > 0 {
                                let x_gpu = unsafe { (self.norm_buf.ptr as *const f32).add(b_ane * self.cfg.n_embd) };
                                let y_gpu = unsafe { (self.proj_out.ptr as *mut f32).add(b_ane * self.cfg.n_embd) };
                                if matches!(mlp.w_gate.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) {
                                    unsafe {
                                        ops::rad_quantize_q8_1(s, x_gpu, self.xq_buf.ptr, n_embd, b_gpu as i32);
                                    }
                                }
                                Self::run_dense_mlp_on(
                                    s,
                                    mlp,
                                    self.hadamard.as_ref(),
                                    self.xq_buf.ptr,
                                    x_gpu,
                                    self.rot_buf.ptr as *mut f32,
                                    self.gate_buf.ptr as *mut f32,
                                    self.up_buf.ptr as *mut f32,
                                    self.act_buf.ptr as *mut f32,
                                    self.xq_buf.ptr,
                                    y_gpu,
                                    b_gpu,
                                    act_i,
                                )?;
                                unsafe { ops_ext::rad_mtl_flush_async(s) };
                            }
                            let ok = unsafe {
                                ops_ext::rad_ane_llm_swiglu_ffn(
                                    s,
                                    mlp.w_gate.w.ptr as *const u8,
                                    mlp.w_up.w.ptr as *const u8,
                                    mlp.w_down.w.ptr as *const u8,
                                    fc,
                                    self.norm_buf.ptr as *const f32,
                                    self.proj_out.ptr as *mut f32,
                                    n_embd,
                                    n_ff_i,
                                    b_ane as i32,
                                    act_i,
                                    0,
                                )
                            };
                            if ok != 0 {
                                ane_handled = true;
                            } else if b_gpu > 0 {
                                if matches!(mlp.w_gate.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) {
                                    unsafe {
                                        ops::rad_quantize_q8_1(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, n_embd, b_ane as i32);
                                    }
                                }
                                Self::run_dense_mlp_on(
                                    s,
                                    mlp,
                                    self.hadamard.as_ref(),
                                    self.xq_buf.ptr,
                                    self.norm_buf.ptr as *const f32,
                                    self.rot_buf.ptr as *mut f32,
                                    self.gate_buf.ptr as *mut f32,
                                    self.up_buf.ptr as *mut f32,
                                    self.act_buf.ptr as *mut f32,
                                    self.xq_buf.ptr,
                                    self.proj_out.ptr as *mut f32,
                                    b_ane,
                                    act_i,
                                )?;
                                ane_handled = true;
                            }
                        }
                    }
                    #[cfg(not(target_os = "macos"))]
                    let ane_handled = false;
                    if !ane_handled {
                        let ffn_x_ptr = if ffn_rot_fused {
                            self.rot_buf.ptr as *const f32
                        } else if mlp.rot_in {
                            if let Some(ref h) = self.hadamard {
                                unsafe { ops_ext::rad_llm_fwht(s, self.norm_buf.ptr as *const f32, h.signs_ptr(self.cfg.n_embd), self.rot_buf.ptr as *mut f32, n_embd, b as i32, h.block_size as i32, h.fwd_mode(), 0, 0, 0); }
                                self.rot_buf.ptr as *const f32
                            } else {
                                self.norm_buf.ptr as *const f32
                            }
                        } else {
                            self.norm_buf.ptr as *const f32
                        };
                        if !ffn_q8_ready || mlp.rot_in {
                            if matches!(mlp.w_gate.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) {
                                unsafe {
                                    ops::rad_quantize_q8_1(s, ffn_x_ptr, self.xq_buf.ptr, n_embd, b as i32);
                                }
                            }
                        }
                        Self::run_dense_mlp_on(
                            s,
                            mlp,
                            self.hadamard.as_ref(),
                            self.xq_buf.ptr,
                            ffn_x_ptr,
                            self.rot_buf.ptr as *mut f32,
                            self.gate_buf.ptr as *mut f32,
                            self.up_buf.ptr as *mut f32,
                            self.act_buf.ptr as *mut f32,
                            self.xq_buf.ptr,
                            self.proj_out.ptr as *mut f32,
                            b,
                            act_i,
                        )?;
                    }
                }
                StdFfn::Moe(moe) => {
                    let n_exp = moe.experts.len();
                    moe.router.matmul(
                        s,
                        self.norm_buf.ptr as *const f32,
                        self.xq_buf.ptr,
                        self.router_logits.ptr as *mut f32,
                        b,
                    )?;
                    unsafe {
                        ops::rad_zero_f32(s, self.moe_accum.ptr as *mut f32, (b * self.cfg.n_embd) as i32);
                        rad_hip::hipStreamSynchronize(s);
                    }
                    let mut h_logits = vec![0.0f32; b * n_exp];
                    let raw = unsafe { std::slice::from_raw_parts_mut(h_logits.as_mut_ptr() as *mut u8, h_logits.len() * 4) };
                    dev_copy_to_host(&self.router_logits, raw)?;
                    for t in 0..b {
                        let sel = self.route_topk(&h_logits[t * n_exp..(t + 1) * n_exp], moe.router_bias.as_deref());
                        let x_tok = unsafe { (self.norm_buf.ptr as *const f32).add(t * self.cfg.n_embd) };
                        let dst_tok = unsafe { (self.moe_accum.ptr as *mut f32).add(t * self.cfg.n_embd) };
                        for (ei, wt) in sel {
                            let exp = &moe.experts[ei];
                            unsafe {
                                ops::rad_quantize_q8_1(s, x_tok, self.xq_buf.ptr, n_embd, 1);
                            }
                            Self::run_dense_mlp_on(
                                s,
                                exp,
                                self.hadamard.as_ref(),
                                self.xq_buf.ptr,
                                x_tok,
                                self.rot_buf.ptr as *mut f32,
                                self.gate_buf.ptr as *mut f32,
                                self.up_buf.ptr as *mut f32,
                                self.act_buf.ptr as *mut f32,
                                self.xq_buf.ptr,
                                self.proj_out.ptr as *mut f32,
                                1,
                                act_i,
                            )?;
                            unsafe {
                                ops_ext::rad_llm_scale_add(s, dst_tok, self.proj_out.ptr as *const f32, wt, n_embd, 1);
                            }
                        }
                    }
                    if let Some(ref sh) = moe.shared {
                        unsafe {
                            ops::rad_quantize_q8_1(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, n_embd, b as i32);
                        }
                        Self::run_dense_mlp_on(
                            s,
                            sh,
                            self.hadamard.as_ref(),
                            self.xq_buf.ptr,
                            self.norm_buf.ptr as *const f32,
                            self.rot_buf.ptr as *mut f32,
                            self.gate_buf.ptr as *mut f32,
                            self.up_buf.ptr as *mut f32,
                            self.act_buf.ptr as *mut f32,
                            self.xq_buf.ptr,
                            self.proj_out.ptr as *mut f32,
                            b,
                            act_i,
                        )?;
                        if let Some(ref sg) = moe.shared_gate {
                            q4hc::apply_shared_expert_gate(s, &self.norm_buf, sg, &mut self.proj_out, self.cfg.n_embd, b)?;
                        }
                        unsafe {
                            ops_ext::rad_llm_res_add_batch(s, self.moe_accum.ptr as *mut f32, self.proj_out.ptr as *const f32, n_embd, b as i32);
                        }
                    }
                    unsafe {
                        rad_hip::hipMemcpyAsync(
                            self.proj_out.ptr,
                            self.moe_accum.ptr,
                            b * self.cfg.n_embd * 4,
                            rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                            s,
                        );
                    }
                }
                StdFfn::MoeStacked(moe) => {
                    if b >= 1024 {
                        if let Some(ref sg) = moe.shared_gate {
                            unsafe { ops_ext::rad_llm_precompute_shared_gate(s, self.norm_buf.ptr as *const f32, sg.ptr as *const f32, n_embd, b as i32); }
                        }
                    }
                    let pf_topk_ov = if b >= 2048 && self.layers.len() >= 32 {
                        static PF_TOPK: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
                        let &(pk, pe) = PF_TOPK.get_or_init(|| {
                            let k = std::env::var("RAD_PF_MOE_TOPK").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
                            let e = std::env::var("RAD_PF_MOE_EDGE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(6);
                            (k, e)
                        });
                        if pk > 0 && pk < self.cfg.n_expert_used && li >= pe && li + pe < self.layers.len() {
                            Some(pk)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let sc = self.stacked_moe_scratch.as_ref().ok_or_else(|| anyhow::anyhow!("missing stacked moe scratch"))?;
                    let dst_routed = if moe.shared.is_some() { &self.moe_accum } else { &self.proj_out };
                    let defer_moe_red = b >= 2
                        && moe.shared.is_some()
                        && moe.shared_gate.is_some()
                        && allreduce.is_none()
                        && self.tp_world <= 1
                        && self.layers[li].post_ffn_norm.is_none()
                        && (self.cfg.n_embd & 3) == 0
                        && self.hc.as_ref().map_or(false, |h| h.hc_mult <= 4 && h.layers[li].ffn.fused_inject);
                    if defer_moe_red {
                        unsafe { ops_ext::rad_llm_moe_defer_reduce(self.moe_accum.ptr as *const f32, 1); }
                    }
                    #[cfg(target_os = "macos")]
                    let moe_sh_conc = b >= 17 && moe.shared.is_some() && moe.gguf_iq_types.is_none() && moe.ssd_stream.is_none() && unsafe { ops_ext::rad_mtl_is_compact_nax() == 0 };
                    #[cfg(target_os = "macos")]
                    if moe_sh_conc {
                        unsafe { q4hc::rad_mtl_concurrent_enter(s); }
                    }
                    #[cfg(target_os = "macos")]
                    let defer_sh_after_routed = moe_sh_conc && b >= 256;
                    #[cfg(not(target_os = "macos"))]
                    let defer_sh_after_routed = false;
                    let (routed_done, mut sh_done) = if defer_sh_after_routed {
                        (false, false)
                    } else {
                        q4hc::try_ane_moe_shared_overlap(s, moe, sc, &self.cfg, &self.norm_buf, &self.xq_buf, &self.router_logits, &self.moe_accum, &self.proj_out, b, act_i, ffn_q8_ready, self.hadamard.is_some())?
                    };
                    if !routed_done {
                        #[cfg(target_os = "macos")]
                        if moe_sh_conc && sh_done {
                            unsafe { q4hc::rad_mtl_next_no_barrier(s); }
                        }
                        if b <= 128 && pf_topk_ov.is_none() && moe.shared.is_some() {
                            sh_done = q4hc::run_stacked_moe_routed_with_shared(s, moe, sc, &self.cfg, &self.norm_buf, &self.xq_buf, &self.router_logits, dst_routed, &self.act_buf, &self.proj_out, b, act_i, ffn_q8_ready, pf_topk_ov)?;
                        } else {
                            q4hc::run_stacked_moe_routed_topk(s, moe, sc, &self.cfg, &self.norm_buf, &self.xq_buf, &self.router_logits, dst_routed, b, act_i, ffn_q8_ready, pf_topk_ov)?;
                        }
                    }
                    if defer_sh_after_routed && !sh_done {
                        #[cfg(target_os = "macos")]
                        unsafe { q4hc::rad_mtl_next_no_barrier(s); }
                        let (_, sd) = q4hc::try_ane_moe_shared_overlap(s, moe, sc, &self.cfg, &self.norm_buf, &self.xq_buf, &self.router_logits, &self.moe_accum, &self.proj_out, b, act_i, ffn_q8_ready, self.hadamard.is_some())?;
                        sh_done = sd;
                    }
                    if defer_moe_red {
                        unsafe { ops_ext::rad_llm_moe_defer_reduce(std::ptr::null(), 0); }
                    }
                    if let Some(ref sh) = moe.shared {
                        if !sh_done {
                            #[cfg(target_os = "macos")]
                            if moe_sh_conc {
                                unsafe { q4hc::rad_mtl_next_no_barrier(s); }
                            }
                            if !ffn_q8_ready
                                && (moe.gguf_iq_types.is_some() || moe.ssd_stream.is_some())
                                && matches!(sh.w_gate.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                            {
                                unsafe {
                                    ops::rad_quantize_q8_1(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, n_embd, b as i32);
                                }
                            }
                            Self::run_dense_mlp_on(s, sh, self.hadamard.as_ref(), self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.rot_buf.ptr as *mut f32, self.gate_buf.ptr as *mut f32, self.up_buf.ptr as *mut f32, self.act_buf.ptr as *mut f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b, act_i)?;
                        }
                        #[cfg(target_os = "macos")]
                        if moe_sh_conc {
                            unsafe { q4hc::rad_mtl_concurrent_leave(s); }
                        }
                        if let (Some(ref sg), Some(ref hc)) = (&moe.shared_gate, &self.hc) {
                            if allreduce.is_none() && self.tp_world <= 1 && self.layers[li].post_ffn_norm.is_none() {
                                let need_cap_here = !use_block_input_tap && (capture_layers.as_ref().map_or(false, |c| c.iter().any(|(idx, _)| *idx == global_li + 1)) || self.prefill_cap.as_ref().map_or(false, |c| c.active && c.layer_ids.contains(&(global_li + 1))));
                                let can_fuse_next = self.looped.is_none() && li + 1 < self.layers.len() && !need_cap_here && self.ple.as_ref().map_or(true, |p| p.layer_slot_idx(global_li + 1).is_none());
                                let next_attn_needs_q8 = if li + 1 < self.layers.len() {
                                    match &self.layers[li + 1].attn {
                                        StdAttn::ShortConv(sc) => !sc.rot_in && matches!(sc.in_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0),
                                        StdAttn::Gqa(gqa) => !gqa.rot_in && (matches!(gqa.wq.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) || self.qsa.is_some()),
                                        StdAttn::Gdn(gdn) => !gdn.rot_in && matches!(gdn.wqkv.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0),
                                        StdAttn::Mla(_) => true,
                                        StdAttn::Dsv41(_) => false,
                                    }
                                } else { false };
                                let next_cap_tap = use_block_input_tap && (capture_layers.as_ref().map_or(false, |c| c.iter().any(|(idx, _)| *idx == global_li + 1)) || self.prefill_cap.as_ref().map_or(false, |c| c.active && c.layer_ids.contains(&(global_li + 1))));
                                let ring_ok = can_fuse_next && li + 1 < self.layers.len() && next_attn_needs_q8;
                                let need_f32_next = if li + 1 < self.layers.len() {
                                    hc_ring_next_needs_f32(
                                        classify_next_attn_f32(&self.layers[li + 1].attn),
                                        self.qsa.is_some(),
                                        next_cap_tap,
                                        skip_tail,
                                        li + 2 == self.layers.len(),
                                    )
                                } else {
                                    true
                                };
                                if ring_ok && hc.try_post_ffn_shared_moe_next_pre_attn_ring(s, li, &self.norm_buf, sg, &self.proj_out, &self.moe_accum, self.xq_buf.ptr, b, self.cfg.rms_eps, true, !need_f32_next) {
                                    hc_post_ffn_done = true;
                                    hc_next_pre_attn_done = true;
                                } else if can_fuse_next && hc.try_post_ffn_shared_moe_next_norm(s, li, &self.norm_buf, sg, &self.proj_out, &self.moe_accum, self.xq_buf.ptr, b, self.cfg.rms_eps) {
                                    hc_post_ffn_done = true;
                                    hc_next_norm_done = true;
                                } else if hc.try_post_ffn_shared_moe(s, li, &self.norm_buf, sg, &self.proj_out, &self.moe_accum, b) {
                                    hc_post_ffn_done = true;
                                }
                            }
                        }
                        if !hc_post_ffn_done {
                            if let Some(ref sg) = moe.shared_gate {
                                q4hc::apply_shared_expert_gate_dev(s, &self.norm_buf, sg, &mut self.proj_out, self.cfg.n_embd, b)?;
                            }
                            unsafe {
                                ops_ext::rad_llm_res_add_batch(s, self.proj_out.ptr as *mut f32, self.moe_accum.ptr as *const f32, n_embd, b as i32);
                            }
                        }
                    }
                }
            }

            if !hc_post_ffn_done {
                if let Some(ref mut ar) = allreduce { Self::allreduce_proj_out(s, &mut self.proj_out, &mut self.ar_host_buf, b * self.cfg.n_embd, (global_li * 2 + 1) as u32, *ar)?; } else if self.tp_world > 1 { self.maybe_tp_allreduce(s, self.proj_out.ptr as *mut f32, b * self.cfg.n_embd, (global_li * 2 + 1) as u32)?; }
                if allow_defer && li + 1 < self.layers.len() {
                    has_pending_res = true;
                    pending_post_ffn = self.layers[li]
                        .post_ffn_norm
                        .as_ref()
                        .map(|d| d.ptr as *const f32)
                        .unwrap_or(std::ptr::null());
                } else {
                    if let Some(ref pfn) = self.layers[li].post_ffn_norm {
                        unsafe {
                            ops_ext::rad_llm_rmsnorm(
                                s,
                                self.proj_out.ptr as *const f32,
                                pfn.ptr as *const f32,
                                self.proj_out.ptr as *mut f32,
                                n_embd,
                                b as i32,
                                self.cfg.post_norm_eps,
                                self.cfg.norm_weight_offset,
                            );
                        }
                    }
                    if let Some(ref dsv_mhc) = self.dsv41_mhc {
                        dsv_mhc.post_ffn(s, &self.proj_out, b)?;
                    } else if let Some(ref mut hc) = self.hc {
                        hc.post_sublayer(s, li, true, &self.proj_out, b)?;
                    } else {
                        unsafe {
                            ops_ext::rad_llm_res_add_batch(s, self.cur.ptr as *mut f32, self.proj_out.ptr as *const f32, n_embd, b as i32);
                        }
                    }
                }
            }

            if self.hc.is_none() || !use_block_input_tap {
                self.maybe_capture_layer(global_li + 1, b, false, &mut capture_layers)?;
            }
            self.loop_after_visit(li, pass, b)?;
            #[cfg(target_os = "macos")]
            if b >= 64 && !self.graph_capturing {
                let flush_step = if b >= 256 && self.hc.is_some() {
                    static CB_LAYERS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                    *CB_LAYERS.get_or_init(|| {
                        std::env::var("RAD_MTL_PREFILL_CB_LAYERS")
                            .ok()
                            .and_then(|v| v.parse::<usize>().ok())
                            .unwrap_or(1)
                    })
                } else {
                    0
                };
                if (flush_step > 0 && (li + 1) % flush_step == 0) || li == 0 || li == 3 {
                    unsafe { ops_ext::rad_mtl_flush_async(s); }
                }
            }
        }
        if self.has_lm_head {
            if let Some(ref dsv_mhc) = self.dsv41_mhc {
                dsv_mhc.collapse_mean(s, &self.cur, b)?;
            } else if let Some(ref hc) = self.hc {
                hc.sync_prefill_bf16(s, b, self.layers.len(), self.layers.len(), false, &mut hc_bf16_on);
                hc.collapse_to_out(s, &mut self.cur, self.xq_buf.ptr, b, self.cfg.rms_eps, self.cfg.norm_weight_offset, false)?;
            }
        }
        Ok(())
    }
    pub fn prefill(&mut self, tokens: &[i32]) -> Result<i32> {
        if tokens.is_empty() { anyhow::bail!("empty prompt"); }
        if let Some(tt) = self.tt_muse() {
            let _ = tt.reset_seq(0);
            let tok = tt.prefill(0, tokens, 0).map_err(|e| anyhow::anyhow!("{e}"))?;
            self.pos = tokens.len();
            return Ok(tok);
        }
        if let Some(tt) = self.tt_qwen4.clone() {
            let _ = tt.reset_seq(0);
            self.tt_reset_ple_prev(0);
            let ple_emb = self.tt_gather_ple_seq(0, tokens);
            let tok = tt.prefill(0, tokens, &ple_emb, 0).map_err(|e| anyhow::anyhow!("{e}"))?;
            self.pos = tokens.len();
            self.tt_advance_ple_prev(0, tokens);
            return Ok(tok);
        }
        self.reset();
        let has_taps = !self.anchor_tap_layers.is_empty();
        let mut off = 0usize;
        while off < tokens.len() {
            let chunk = (tokens.len() - off).min(self.max_batch);
            let pos_ids: Vec<i32> = (off..off + chunk).map(|i| i as i32).collect();
            let is_last = off + chunk == tokens.len();
            self.skip_last_layer_tail = if !is_last { 2 } else { 1 };
            if has_taps && is_last {
                let cap_ids: Vec<usize> = self.anchor_tap_layers.iter().map(|&lid| lid + 1).collect();
                if self.begin_prefill_dev_cap(&cap_ids, chunk - 1, 1)? {
                    self.forward_chunk(&tokens[off..off + chunk], &pos_ids, off, None, None)?;
                    let cap_ptr = self.end_prefill_dev_cap();
                    if !cap_ptr.is_null() {
                        if let Some(ref dst) = self.d_anchor_taps {
                            let bytes = cap_ids.len() * self.cfg.n_embd * 4;
                            unsafe {
                                rad_hip::hipMemcpyAsync(
                                    dst.ptr,
                                    cap_ptr as *const core::ffi::c_void,
                                    bytes,
                                    rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                                    self.stream,
                                );
                            }
                        }
                    }
                } else {
                    let mut cap: Vec<(usize, Vec<f32>)> = cap_ids.into_iter().map(|id| (id, Vec::new())).collect();
                    self.forward_chunk_ext(Some(&tokens[off..off + chunk]), None, &pos_ids, off, None, Some(&mut cap), None)?;
                    let n_embd = self.cfg.n_embd;
                    let last_r = chunk - 1;
                    let mut flat = vec![0.0f32; cap.len() * n_embd];
                    for (ci, (_, buf)) in cap.iter().enumerate() {
                        if buf.len() >= (last_r + 1) * n_embd {
                            flat[ci * n_embd..(ci + 1) * n_embd]
                                .copy_from_slice(&buf[last_r * n_embd..(last_r + 1) * n_embd]);
                        }
                    }
                    if let Some(ref mut dst) = self.d_anchor_taps {
                        let fb = unsafe { std::slice::from_raw_parts(flat.as_ptr() as *const u8, flat.len() * 4) };
                        dev_copy_from(dst, fb, Some(self.stream))?;
                    }
                }
            } else {
                self.forward_chunk(&tokens[off..off + chunk], &pos_ids, off, None, None)?;
            }
            off += chunk;
            self.pos = off;
        }
        let last_chunk_len = ((tokens.len() - 1) % self.max_batch) + 1;
        self.compute_last_logits_and_argmax(last_chunk_len - 1)
    }

    pub fn collect_embed_patches_for_chunk(
        n_embd: usize,
        chunk_start: usize,
        chunk_len: usize,
        img_spans: &[(usize, &[f32])],
    ) -> Vec<(usize, Vec<f32>)> {
        let mut out = Vec::new();
        if n_embd == 0 || chunk_len == 0 {
            return out;
        }
        let chunk_end = chunk_start + chunk_len;
        for &(span_start, flat) in img_spans {
            let span_toks = flat.len() / n_embd;
            let span_end = span_start + span_toks;
            if span_end <= chunk_start || span_start >= chunk_end {
                continue;
            }
            let ov_start = span_start.max(chunk_start);
            let ov_end = span_end.min(chunk_end);
            let local_row = ov_start - chunk_start;
            let src_row = ov_start - span_start;
            let rows = ov_end - ov_start;
            let slice = flat[src_row * n_embd..(src_row + rows) * n_embd].to_vec();
            out.push((local_row, slice));
        }
        out
    }

    pub fn stage_embed_patches_for_chunk(
        &mut self,
        chunk_start: usize,
        chunk_len: usize,
        img_spans: &[(usize, &[f32])],
    ) {
        self.pending_embed_patches = Self::collect_embed_patches_for_chunk(
            self.cfg.n_embd,
            chunk_start,
            chunk_len,
            img_spans,
        );
    }

    pub(super) fn tt_flatten_img_spans(
        n_embd: usize,
        start_pos: usize,
        total: usize,
        img_spans: &[(usize, &[f32])],
    ) -> (Vec<i32>, Vec<f32>) {
        let mut img_pos = Vec::new();
        let mut img_emb = Vec::new();
        if n_embd == 0 || start_pos >= total {
            return (img_pos, img_emb);
        }
        for &(span_start, flat) in img_spans {
            let span_toks = flat.len() / n_embd;
            let span_end = span_start + span_toks;
            if span_end <= start_pos || span_start >= total {
                continue;
            }
            let ov_start = span_start.max(start_pos);
            let ov_end = span_end.min(total);
            for p in ov_start..ov_end {
                let src_r = p - span_start;
                img_pos.push((p - start_pos) as i32);
                img_emb.extend_from_slice(&flat[src_r * n_embd..(src_r + 1) * n_embd]);
            }
        }
        (img_pos, img_emb)
    }

    pub fn prefill_with_embeds(&mut self, tokens: &[i32], img_spans: &[(usize, &[f32])]) -> Result<i32> {
        if tokens.is_empty() { anyhow::bail!("empty prompt"); }
        if let Some(tt) = self.tt_qwen4.clone() {
            let _ = tt.reset_seq(0);
            self.tt_reset_ple_prev(0);
            let ple_emb = self.tt_gather_ple_seq(0, tokens);
            let tok = if img_spans.is_empty() {
                tt.prefill(0, tokens, &ple_emb, 0).map_err(|e| anyhow::anyhow!("{e}"))?
            } else {
                let (img_pos, img_emb) = Self::tt_flatten_img_spans(self.cfg.n_embd, 0, tokens.len(), img_spans);
                tt.prefill_embeds(0, tokens, &ple_emb, 0, &img_pos, &img_emb).map_err(|e| anyhow::anyhow!("{e}"))?
            };
            self.pos = tokens.len();
            self.tt_advance_ple_prev(0, tokens);
            return Ok(tok);
        }
        if img_spans.is_empty() && self.tt_muse().is_some() {
            return self.prefill(tokens);
        }
        self.reset();
        let mut off = 0usize;
        let mut last_chunk_len = 1usize;
        while off < tokens.len() {
            let chunk = (tokens.len() - off).min(self.max_batch);
            let pos_ids: Vec<i32> = (off..off + chunk).map(|i| i as i32).collect();
            self.stage_embed_patches_for_chunk(off, chunk, img_spans);
            self.forward_chunk(&tokens[off..off + chunk], &pos_ids, off, None, None)?;
            off += chunk;
            self.pos = off;
            last_chunk_len = chunk;
        }
        self.compute_last_logits_and_argmax(last_chunk_len - 1)
    }

    pub fn prefill_seq_with_embeds(
        &mut self,
        seq: usize,
        tokens: &[i32],
        img_spans: &[(usize, &[f32])],
        mut dr: Option<&mut crate::ubtree::UBTreeDrafter>,
    ) -> Result<i32> {
        if tokens.is_empty() { anyhow::bail!("empty prompt"); }
        if dr.is_none() {
            if let Some(tt) = self.tt_qwen4.clone() {
                let _ = tt.reset_seq(seq);
                self.tt_reset_ple_prev(seq);
                let ple_emb = self.tt_gather_ple_seq(seq, tokens);
                let tok = if img_spans.is_empty() {
                    tt.prefill(seq, tokens, &ple_emb, 0).map_err(|e| anyhow::anyhow!("{e}"))?
                } else {
                    let (img_pos, img_emb) = Self::tt_flatten_img_spans(self.cfg.n_embd, 0, tokens.len(), img_spans);
                    tt.prefill_embeds(seq, tokens, &ple_emb, 0, &img_pos, &img_emb).map_err(|e| anyhow::anyhow!("{e}"))?
                };
                if seq == 0 {
                    self.pos = tokens.len();
                } else if let Some(ref mut m) = self.multi {
                    if let Some(slot) = m.extra.get_mut(seq - 1) {
                        slot.pos = tokens.len();
                    }
                }
                self.tt_advance_ple_prev(seq, tokens);
                return Ok(tok);
            }
        }
        if img_spans.is_empty() && dr.is_none() && self.tt_muse().is_some() {
            return self.prefill_seq(seq, tokens);
        }
        if seq != 0 {
            self.swap_slot_with_zero(seq);
        }
        let n_embd = self.cfg.n_embd;
        let prompt_n = tokens.len();
        let res = (|| -> Result<i32> {
            self.reset();
            if let Some(ref mut d) = dr {
                d.reset_seq(seq);
            }
            let mut off = 0usize;
            let mut last_chunk_len = 1usize;
            while off < prompt_n {
                let chunk = (prompt_n - off).min(self.max_batch);
                let pos_ids: Vec<i32> = (off..off + chunk).map(|i| i as i32).collect();
                self.stage_embed_patches_for_chunk(off, chunk, img_spans);
                if let Some(ref mut d) = dr {
                    let target_layer_ids = d.target_layer_ids.clone();
                    let cap_layer_ids: Vec<usize> = target_layer_ids.iter().map(|&lid| lid + 1).collect();
                    let n_cap = target_layer_ids.len();
                    let swa_tail = d.swa_keep_tail();
                    let (skip, keep) = match swa_tail {
                        Some(w) => {
                            let earliest = prompt_n.saturating_sub(w);
                            if earliest >= off + chunk {
                                (chunk, 0)
                            } else {
                                let sk = earliest.saturating_sub(off).min(chunk);
                                (sk, chunk - sk)
                            }
                        }
                        None => (0, chunk),
                    };
                    if keep > 0 {
                        if self.begin_prefill_dev_cap(&cap_layer_ids, skip, keep)? {
                            let run_res = self.forward_chunk_ext(Some(&tokens[off..off + chunk]), None, &pos_ids, off, None, None, None);
                            let cap_ptr = self.end_prefill_dev_cap();
                            run_res?;
                            if skip > 0 {
                                d.set_ctx_len_seq(seq, off + skip);
                            }
                            d.inject_context_dev_seq(seq, self.stream, cap_ptr, off + skip, keep)?;
                        } else {
                            let mut cap: Vec<(usize, Vec<f32>)> = cap_layer_ids.iter().map(|&lid| (lid, Vec::new())).collect();
                            self.forward_chunk_ext(Some(&tokens[off..off + chunk]), None, &pos_ids, off, None, Some(&mut cap), None)?;
                            if skip > 0 {
                                d.set_ctx_len_seq(seq, off + skip);
                            }
                            let mut concat_feats = vec![0.0f32; keep * n_cap * n_embd];
                            for t in 0..keep {
                                let src_t = skip + t;
                                let dst_tok = t * n_cap * n_embd;
                                for (ci, (_, buf)) in cap.iter().enumerate() {
                                    let src_off = src_t * n_embd;
                                    let dst_off = dst_tok + ci * n_embd;
                                    concat_feats[dst_off..dst_off + n_embd].copy_from_slice(&buf[src_off..src_off + n_embd]);
                                }
                            }
                            d.inject_context_seq(seq, &concat_feats, off + skip, keep)?;
                        }
                    } else {
                        self.forward_chunk_ext(Some(&tokens[off..off + chunk]), None, &pos_ids, off, None, None, None)?;
                        d.set_ctx_len_seq(seq, off + chunk);
                    }
                } else if !self.anchor_tap_layers.is_empty() && off + chunk == prompt_n {
                    let cap_ids: Vec<usize> = self.anchor_tap_layers.iter().map(|&lid| lid + 1).collect();
                    if self.begin_prefill_dev_cap(&cap_ids, chunk - 1, 1)? {
                        self.forward_chunk(&tokens[off..off + chunk], &pos_ids, off, None, None)?;
                        let cap_ptr = self.end_prefill_dev_cap();
                        if !cap_ptr.is_null() {
                            if let Some(ref dst) = self.d_anchor_taps {
                                let bytes = cap_ids.len() * n_embd * 4;
                                unsafe {
                                    rad_hip::hipMemcpyAsync(
                                        dst.ptr,
                                        cap_ptr as *const core::ffi::c_void,
                                        bytes,
                                        rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                                        self.stream,
                                    );
                                }
                            }
                        }
                    } else {
                        let mut cap: Vec<(usize, Vec<f32>)> = cap_ids.into_iter().map(|id| (id, Vec::new())).collect();
                        self.forward_chunk_ext(Some(&tokens[off..off + chunk]), None, &pos_ids, off, None, Some(&mut cap), None)?;
                        let last_r = chunk - 1;
                        let mut flat = vec![0.0f32; cap.len() * n_embd];
                        for (ci, (_, buf)) in cap.iter().enumerate() {
                            if buf.len() >= (last_r + 1) * n_embd {
                                flat[ci * n_embd..(ci + 1) * n_embd]
                                    .copy_from_slice(&buf[last_r * n_embd..(last_r + 1) * n_embd]);
                            }
                        }
                        if let Some(ref mut dst) = self.d_anchor_taps {
                            let fb = unsafe { std::slice::from_raw_parts(flat.as_ptr() as *const u8, flat.len() * 4) };
                            dev_copy_from(dst, fb, Some(self.stream))?;
                        }
                    }
                } else {
                    self.forward_chunk(&tokens[off..off + chunk], &pos_ids, off, None, None)?;
                }
                off += chunk;
                self.pos = off;
                last_chunk_len = chunk;
            }
            self.compute_last_logits_and_argmax(last_chunk_len - 1)
        })();
        if seq != 0 {
            self.swap_slot_with_zero(seq);
        }
        res
    }
    pub fn step(&mut self, tok: i32) -> Result<i32> {
        if let Some(tt) = self.tt_muse() {
            let pos = self.pos;
            let next = tt.step_decode(0, tok, pos).map_err(|e| anyhow::anyhow!("{e}"))?;
            self.pos = pos + 1;
            return Ok(next);
        }
        if let Some(tt) = self.tt_qwen4.clone() {
            let pos = self.pos;
            let ple_emb = self.tt_gather_ple_seq(0, &[tok]);
            let next = tt.step_decode(0, tok, pos, &ple_emb).map_err(|e| anyhow::anyhow!("{e}"))?;
            self.pos = pos + 1;
            self.tt_advance_ple_prev(0, &[tok]);
            return Ok(next);
        }
        self.step_fast(tok)
    }
    pub fn step_hidden_in(&mut self, hidden_in: &[f32]) -> Result<Vec<f32>> {
        let pos = self.pos;
        if pos >= self.max_ctx {
            self.reset();
        }
        let cur_pos = self.pos;
        self.skip_last_layer_tail = 0;
        self.forward_chunk_ext(None, Some(hidden_in), &[cur_pos as i32], cur_pos, None, None, None)?;
        self.pos = cur_pos + 1;
        let s = self.stream;
        let n_embd = self.cfg.n_embd;
        unsafe {
            ops_ext::rad_llm_rmsnorm(
                s,
                self.cur.ptr as *const f32,
                self.out_norm.ptr as *const f32,
                self.norm_buf.ptr as *mut f32,
                n_embd as i32,
                1,
                self.cfg.rms_eps,
                self.cfg.norm_weight_offset,
            );
            rad_hip::hipStreamSynchronize(s);
        }
        let mut out = vec![0.0f32; n_embd];
        let raw = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n_embd * 4) };
        dev_copy_to_host(&self.norm_buf, raw)?;
        Ok(out)
    }
    pub fn step_hidden_in_with_tok(&mut self, hidden_in: &[f32]) -> Result<(Vec<f32>, i32)> {
        let h = self.step_hidden_in(hidden_in)?;
        let tok = self.compute_last_logits_and_argmax(0)?;
        Ok((h, tok))
    }
    pub fn copy_logits(&mut self) -> Result<Vec<f32>> {
        if self.tt_qwen4.is_some() || self.tt_muse().is_some() {
            anyhow::bail!("copy_logits unsupported on native tt engine");
        }
        self.materialize_logits_if_screened()?;
        let mut out = vec![0.0f32; self.cfg.vocab_size];
        let raw = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 4) };
        dev_copy_to_host(&self.logits_buf, raw)?;
        Ok(out)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NextAttnF32Kind {
    Gdn,
    Mla,
    Dsv41,
    Gqa { all_q4_or_q8: bool, has_lora: bool },
    ShortConv { is_q4_or_q8: bool, has_lora: bool },
}

fn classify_next_attn_f32(attn: &StdAttn) -> NextAttnF32Kind {
    match attn {
        StdAttn::Gdn(_) => NextAttnF32Kind::Gdn,
        StdAttn::Mla(_) => NextAttnF32Kind::Mla,
        StdAttn::Dsv41(_) => NextAttnF32Kind::Dsv41,
        StdAttn::Gqa(gqa) => NextAttnF32Kind::Gqa {
            all_q4_or_q8: matches!(gqa.wq.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                && matches!(gqa.wk.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                && matches!(gqa.wv.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                && gqa.attn_gate.as_ref().map_or(true, |ag| matches!(ag.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)),
            has_lora: !gqa.wq.lora.is_empty()
                || !gqa.wk.lora.is_empty()
                || !gqa.wv.lora.is_empty()
                || gqa.attn_gate.as_ref().map_or(false, |ag| !ag.lora.is_empty()),
        },
        StdAttn::ShortConv(sc) => NextAttnF32Kind::ShortConv {
            is_q4_or_q8: matches!(sc.in_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0),
            has_lora: !sc.in_proj.lora.is_empty(),
        },
    }
}

pub(crate) fn hc_ring_next_needs_f32(
    kind: NextAttnF32Kind,
    has_qsa: bool,
    next_cap_tap: bool,
    skip_tail: u8,
    is_last_layer: bool,
) -> bool {
    if next_cap_tap || ((skip_tail == 1 || skip_tail == 2) && is_last_layer) {
        return true;
    }
    match kind {
        NextAttnF32Kind::Gdn | NextAttnF32Kind::Mla | NextAttnF32Kind::Dsv41 => true,
        NextAttnF32Kind::Gqa { all_q4_or_q8, has_lora } => has_qsa || !all_q4_or_q8 || has_lora,
        NextAttnF32Kind::ShortConv { is_q4_or_q8, has_lora } => !is_q4_or_q8 || has_lora,
    }
}

pub(crate) fn use_gqa_f32_direct_q4_matmul(
    b: usize,
    hc_attn_q8_ready: bool,
    swa_ring_ok: bool,
    is_q4_only: bool,
) -> bool {
    b >= 65 && !hc_attn_q8_ready && swa_ring_ok && is_q4_only
}

pub(crate) fn gqa_elem_gate_batch_arg(
    is_macos: bool,
    b: usize,
    rot_o: bool,
    wo_is_q4_or_q8: bool,
    wo_has_lora: bool,
    q_stride: usize,
) -> i32 {
    if !is_macos && b >= 65 && !rot_o && wo_is_q4_or_q8 && !wo_has_lora && (q_stride & 63) == 0 {
        -(b as i32)
    } else {
        b as i32
    }
}

#[cfg(any(target_os = "macos", test))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn mtl_hc_pre_attn_can_skip_f32(
    hc_bf16_on: bool,
    b: usize,
    hc_next_pre_attn_done: bool,
    attn_rot_in: bool,
    attn_needs_q8: bool,
    use_block_input_tap: bool,
    has_capture_layers: bool,
    has_prefill_cap: bool,
    attn_kind: NextAttnF32Kind,
    has_qsa: bool,
    gdn_f16_pair_ok: bool,
) -> bool {
    if !hc_bf16_on
        || b < 512
        || hc_next_pre_attn_done
        || attn_rot_in
        || !attn_needs_q8
        || use_block_input_tap
        || has_capture_layers
        || has_prefill_cap
    {
        return false;
    }
    match attn_kind {
        NextAttnF32Kind::Gdn => gdn_f16_pair_ok,
        NextAttnF32Kind::Gqa { all_q4_or_q8, has_lora } => !has_qsa && all_q4_or_q8 && !has_lora,
        _ => false,
    }
}

#[cfg(any(target_os = "macos", test))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn mtl_hc_pre_ffn_can_skip_f32(
    hc_bf16_on: bool,
    b: usize,
    n_embd: usize,
    ffn_rot_in: bool,
    tp_world: usize,
    is_looped: bool,
    has_post_ffn_norm: bool,
    has_next_layer: bool,
    next_has_ple: bool,
    next_need_cap: bool,
    is_compact_nax: bool,
    resident_q4_moe_with_shared_gate: bool,
) -> bool {
    hc_bf16_on
        && b >= 512
        && (n_embd >> 2) <= 512
        && !ffn_rot_in
        && tp_world <= 1
        && !is_looped
        && !has_post_ffn_norm
        && has_next_layer
        && !next_has_ple
        && !next_need_cap
        && !is_compact_nax
        && resident_q4_moe_with_shared_gate
}

#[cfg(test)]
mod prefill_policy_tests {
    use super::*;

    #[test]
    fn hc_ring_preserves_f32_for_gdn_and_f32_consumers() {
        assert!(hc_ring_next_needs_f32(NextAttnF32Kind::Gdn, false, false, 0, false));
        assert!(hc_ring_next_needs_f32(NextAttnF32Kind::Mla, false, false, 0, false));
        assert!(hc_ring_next_needs_f32(NextAttnF32Kind::Dsv41, false, false, 0, false));
        assert!(hc_ring_next_needs_f32(
            NextAttnF32Kind::Gqa { all_q4_or_q8: true, has_lora: false },
            true,
            false,
            0,
            false
        ));
        assert!(hc_ring_next_needs_f32(
            NextAttnF32Kind::Gqa { all_q4_or_q8: false, has_lora: false },
            false,
            false,
            0,
            false
        ));
        assert!(hc_ring_next_needs_f32(
            NextAttnF32Kind::Gqa { all_q4_or_q8: true, has_lora: true },
            false,
            false,
            0,
            false
        ));
        assert!(hc_ring_next_needs_f32(
            NextAttnF32Kind::Gqa { all_q4_or_q8: true, has_lora: false },
            false,
            true,
            0,
            false
        ));
        assert!(hc_ring_next_needs_f32(
            NextAttnF32Kind::Gqa { all_q4_or_q8: true, has_lora: false },
            false,
            false,
            1,
            true
        ));
        assert!(hc_ring_next_needs_f32(
            NextAttnF32Kind::Gqa { all_q4_or_q8: true, has_lora: false },
            false,
            false,
            2,
            true
        ));
        assert!(!hc_ring_next_needs_f32(
            NextAttnF32Kind::Gqa { all_q4_or_q8: true, has_lora: false },
            false,
            false,
            0,
            false
        ));
        assert!(hc_ring_next_needs_f32(
            NextAttnF32Kind::ShortConv { is_q4_or_q8: false, has_lora: false },
            false,
            false,
            0,
            false
        ));
        assert!(hc_ring_next_needs_f32(
            NextAttnF32Kind::ShortConv { is_q4_or_q8: true, has_lora: true },
            false,
            false,
            0,
            false
        ));
        assert!(!hc_ring_next_needs_f32(
            NextAttnF32Kind::ShortConv { is_q4_or_q8: true, has_lora: false },
            false,
            false,
            0,
            false
        ));
    }

    #[test]
    fn gqa_direct_q4_never_bypasses_hc_prequant_at_any_batch_size() {
        for b in [1usize, 32, 64, 65, 96, 128, 234, 512, 4096] {
            assert!(!use_gqa_f32_direct_q4_matmul(b, true, true, true));
        }
        assert!(!use_gqa_f32_direct_q4_matmul(64, false, true, true));
        assert!(use_gqa_f32_direct_q4_matmul(65, false, true, true));
        assert!(use_gqa_f32_direct_q4_matmul(234, false, true, true));
        assert!(!use_gqa_f32_direct_q4_matmul(234, false, false, true));
        assert!(!use_gqa_f32_direct_q4_matmul(234, false, true, false));
    }

    #[test]
    fn gqa_elem_gate_batch_arg_respects_platform_lora_and_batch_threshold() {
        assert_eq!(gqa_elem_gate_batch_arg(false, 64, false, true, false, 4096), 64);
        assert_eq!(gqa_elem_gate_batch_arg(false, 65, false, true, false, 4096), -65);
        assert_eq!(gqa_elem_gate_batch_arg(false, 234, false, true, false, 4096), -234);
        assert_eq!(gqa_elem_gate_batch_arg(false, 234, false, true, true, 4096), 234);
        assert_eq!(gqa_elem_gate_batch_arg(true, 234, false, true, false, 4096), 234);
        assert_eq!(gqa_elem_gate_batch_arg(false, 234, true, true, false, 4096), 234);
        assert_eq!(gqa_elem_gate_batch_arg(false, 234, false, false, false, 4096), 234);
        assert_eq!(gqa_elem_gate_batch_arg(false, 234, false, true, false, 4080), 234);
    }

    #[test]
    fn mtl_hc_pre_attn_skip_f32_never_leaks_when_next_already_done() {
        let gqa_ok = NextAttnF32Kind::Gqa { all_q4_or_q8: true, has_lora: false };
        assert!(mtl_hc_pre_attn_can_skip_f32(true, 512, false, false, true, false, false, false, gqa_ok, false, false));
        assert!(!mtl_hc_pre_attn_can_skip_f32(true, 512, true, false, true, false, false, false, gqa_ok, false, false));
        assert!(mtl_hc_pre_attn_can_skip_f32(true, 512, false, false, true, false, false, false, NextAttnF32Kind::Gdn, false, true));
        assert!(!mtl_hc_pre_attn_can_skip_f32(true, 512, false, false, true, false, false, false, NextAttnF32Kind::Gdn, false, false));
        assert!(!mtl_hc_pre_attn_can_skip_f32(true, 512, false, false, true, false, false, false, gqa_ok, true, false));
        assert!(!mtl_hc_pre_attn_can_skip_f32(true, 256, false, false, true, false, false, false, gqa_ok, false, false));
    }

    #[test]
    fn mtl_hc_pre_ffn_skip_f32_respects_compact_nax_and_capture() {
        assert!(mtl_hc_pre_ffn_can_skip_f32(true, 512, 2048, false, 1, false, false, true, false, false, false, true));
        assert!(!mtl_hc_pre_ffn_can_skip_f32(true, 512, 2048, false, 1, false, false, true, false, false, true, true));
        assert!(!mtl_hc_pre_ffn_can_skip_f32(true, 512, 2048, false, 1, false, false, true, false, true, false, true));
        assert!(!mtl_hc_pre_ffn_can_skip_f32(true, 512, 2048, false, 1, false, false, false, false, false, false, true));
        assert!(!mtl_hc_pre_ffn_can_skip_f32(true, 512, 2048, false, 1, false, false, true, true, false, false, true));
        assert!(!mtl_hc_pre_ffn_can_skip_f32(true, 512, 4096, false, 1, false, false, true, false, false, false, true));
        assert!(!mtl_hc_pre_ffn_can_skip_f32(true, 512, 2048, false, 1, false, false, true, false, false, false, false));
    }

    #[test]
    fn collect_embed_patches_splits_across_chunks_and_multiple_images() {
        let d = 3usize;
        let img1: Vec<f32> = (0..(4 * d)).map(|i| (i + 1) as f32).collect();
        let img2: Vec<f32> = (0..(2 * d)).map(|i| (100 + i) as f32).collect();
        let spans: Vec<(usize, &[f32])> = vec![(2, &img1), (9, &img2)];

        let c0 = StandardLlm::collect_embed_patches_for_chunk(d, 0, 4, &spans);
        assert_eq!(c0.len(), 1);
        assert_eq!(c0[0].0, 2);
        assert_eq!(c0[0].1, img1[0..2 * d].to_vec());

        let c1 = StandardLlm::collect_embed_patches_for_chunk(d, 4, 6, &spans);
        assert_eq!(c1.len(), 2);
        assert_eq!(c1[0].0, 0);
        assert_eq!(c1[0].1, img1[2 * d..4 * d].to_vec());
        assert_eq!(c1[1].0, 5);
        assert_eq!(c1[1].1, img2[0..1 * d].to_vec());

        let c2 = StandardLlm::collect_embed_patches_for_chunk(d, 10, 4, &spans);
        assert_eq!(c2.len(), 1);
        assert_eq!(c2[0].0, 0);
        assert_eq!(c2[0].1, img2[1 * d..2 * d].to_vec());

        let c3 = StandardLlm::collect_embed_patches_for_chunk(d, 14, 4, &spans);
        assert!(c3.is_empty());
    }
}