use anyhow::{anyhow, Result};
use crate::weights::WeightSource;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchKind {
    Inkling2,
    Qwen3,
    Qwen3Moe,
    Qwen4,
    Qwen4Moe,
    Qwen2,
    Llama,
    Llama4,
    Mistral,
    Mixtral,
    Gemma,
    DeepSeek,
    DeepSeek41,
    Glm4,
    GlmDsa,
    Glm5Next,
    Phi4,
    GptOss,
    MiniMax,
    Ernie5,
    Olmo,
    Cohere,
    Lfm,
    Bonsai,
    NemoChonk,
    MuseGlimmer,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActKind {
    SwiGlu = 0,
    GeGlu = 1,
    Situ = 2,
    SwiGluClamped = 3,
    SquaredReluClamped = 4,
}

#[derive(Debug, Clone)]
pub struct LlmConfig {
    pub arch: ArchKind,
    pub arch_name: String,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rope_dim: usize,
    pub rope_dim_full: usize,
    pub rope_full_head_split: bool,
    pub rope_theta: f32,
    pub rope_theta_local: f32,
    pub rope_neox: bool,
    pub conv_l_cache: usize,
    pub rms_eps: f32,
    pub post_norm_eps: f32,
    pub norm_weight_offset: f32,
    pub embd_scale: f32,
    pub embed_rms_norm: bool,
    pub logit_scale: f32,
    pub qk_scale_factor: f32,
    pub act_kind: ActKind,
    pub has_qk_norm: bool,
    pub has_post_attn_norm: bool,
    pub has_post_ffn_norm: bool,
    pub tie_word_embeddings: bool,
    pub swa_window: usize,
    pub layer_is_swa: Vec<bool>,
    pub layer_no_rope: Vec<bool>,
    pub attn_logit_softcap: f32,
    pub final_logit_softcap: f32,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_shared_expert: usize,
    pub n_ff_shared: usize,
    pub moe_norm_topk: bool,
    pub moe_sigmoid_router: bool,
    pub moe_router_mode: u8,
    pub moe_router_scale: f32,
    pub first_k_dense_replace: usize,
    pub moe_layer_step: usize,
    pub layer_is_moe: Vec<bool>,
    pub n_ff_dense: usize,
    pub has_shared_expert_gate: bool,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub o_groups: usize,
    pub o_lora_rank: usize,
    pub compress_ratios: Vec<usize>,
    pub compress_rope_theta: f32,
    pub kv_source_layers: Vec<usize>,
    pub yarn_factor: f32,
    pub yarn_orig_ctx: usize,
    pub engram_pad_token_id: i32,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub hc_mult: usize,
    pub hc_low_rank: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub ple_layers: Vec<usize>,
    pub ple_ngram_size: usize,
    pub ple_dim: usize,
    pub ple_conv_kernel: usize,
    pub kda_head_dim: usize,
    pub ssm_d_conv: usize,
    pub ssm_state_size: usize,
    pub ssm_n_group: usize,
    pub ssm_dt_rank: usize,
    pub ssm_inner_size: usize,
    pub hadamard_block_size: usize,
    pub gdn_v_grouped: bool,
    pub layer_is_linear: Vec<bool>,
    pub indexer_n_head: usize,
    pub indexer_head_size: usize,
    pub indexer_top_k: usize,
    pub indexer_kpool: usize,
    pub swiglu_clamp: f32,
    pub swiglu_alpha: f32,
    pub eos_token_ids: Vec<i32>,
    pub pad_token_id: i32,
    pub n_nextn_layers: usize,
    pub layer_prefix: String,
    pub weight_prefix: String,
}

impl LlmConfig {
    pub fn detect(src: &WeightSource) -> Result<Self> {
        match src {
            WeightSource::Gguf(g, _, _) => Self::from_gguf(g),
            WeightSource::Rad(r, _, _) => Self::from_radfile(r),
            WeightSource::Safetensors { st, config, .. } => Self::from_hf(src, st, config),
        }
    }

    pub fn is_inkling(path: &std::path::Path) -> bool {
        if let Ok(src) = WeightSource::open(path) {
            if let Ok(cfg) = Self::detect(&src) {
                return cfg.arch == ArchKind::Inkling2;
            }
        }
        false
    }

    pub fn is_moe_layer(&self, li: usize) -> bool {
        if self.n_expert == 0 || self.n_expert_used == 0 {
            return false;
        }
        if let Some(&flag) = self.layer_is_moe.get(li) {
            return flag;
        }
        if li < self.first_k_dense_replace {
            return false;
        }
        let step = self.moe_layer_step.max(1);
        ((li - self.first_k_dense_replace) % step) == 0
    }

    fn map_arch(name: &str) -> ArchKind {
        match name {
            "inkling2_loop" | "inkling2" => ArchKind::Inkling2,
            "qwen4_moe" | "qwen4moe" | "qwen4_next" | "qwen4_vl_moe" | "qwen4exp" | "qwen4_exp" | "qwen4_exp_text" | "qwen4_moe_text" => ArchKind::Qwen4Moe,
            "qwen4" | "qwen4_text" | "qwen4_vl" | "qwen4vl" | "qwen4_dense" => ArchKind::Qwen4,
            "qwen3moe" | "qwen3_moe" | "qwen3_5_moe" | "qwen3_5_moe_text" | "qwen35moe" | "qwen3_8_moe" | "qwen3_8_next" | "qwen3_8_flash_next" | "ornith" | "ornith_moe" | "fish_omni" | "fish_omni_text" => ArchKind::Qwen3Moe,
            "qwen3" | "qwen3vl" | "qwen3_vl" | "qwen3_vl_text" | "qwen35" | "qwen3_5" | "qwen3_5_text" | "qwen3_8" | "qwen3_8_text" | "qwen38" | "prism_hadamard_qwen35" => ArchKind::Qwen3,
            "qwen2" | "qwen2vl" | "qwen2_vl" | "qwen2_5_vl" => ArchKind::Qwen2,
            "gemma" | "gemma2" | "gemma3" | "gemma3_text" | "gemma3n" | "gemma4" | "gemma4_text" | "gemma4_moe" => ArchKind::Gemma,
            "llama4" | "llama4_text" => ArchKind::Llama4,
            "mixtral" => ArchKind::Mixtral,
            "nemochonk" | "nemochonk_nano" | "mistral_nemochonk" => ArchKind::NemoChonk,
            "muse-glimmer" | "muse_glimmer" | "museglimmer" | "muse_glimmer_text" | "muse-glimmer-1.5" | "muse_glimmer_1_5" => ArchKind::MuseGlimmer,
            "mistral" | "mistral3" | "ministral" | "pixtral" => ArchKind::Mistral,
            "deepseek41" | "deepseek_v4_1" | "deepseek_v41" => ArchKind::DeepSeek41,
            "deepseek2" | "deepseek3" | "deepseek_v3" | "deepseek_v4" | "deepseek4" => ArchKind::DeepSeek,
            "glm5-next" | "glm5_next" | "glm5_next_text" | "glm5next" | "glm5_3" | "glm53" | "glm5_3_flash" => ArchKind::Glm5Next,
            "glm_moe_dsa" | "glm-dsa" | "glm_dsa" | "glm5" | "glm5_moe" => ArchKind::GlmDsa,
            "glm4" | "glm4_moe" | "glm4moe" | "glm4_5" | "glm4_5_moe" | "glm4_7" | "glm47" | "chatglm" => ArchKind::Glm4,
            "phi3" | "phi4" | "phi4_multimodal" => ArchKind::Phi4,
            "gpt_oss" | "gptoss" => ArchKind::GptOss,
            "minimax" | "minimax_m2" | "minimax2" | "minimax_m2_5" | "minimax_m3" | "minimax-m3" | "minimax_m3_vl" | "minimax_m3_1" | "minimax_m3_flash" | "minimax_m3_sparse" | "minimax_m4" | "minimax-m4" | "minimax_m4_vl" | "minimax_m4_flash" => ArchKind::MiniMax,
            "ernie5_5_moe" | "ernie5_5" | "ernie55" | "ernie_5_5_moe" | "ernie5" => ArchKind::Ernie5,
            "olmo2" | "olmo3" => ArchKind::Olmo,
            "cohere" | "cohere2" | "command-a" => ArchKind::Cohere,
            "lfm" | "lfm2" | "lfm2moe" | "lfm3" | "lfm3_vl" => ArchKind::Lfm,
            "bonsai" | "bonsai2" | "bonsai3" | "ternary_bonsai" | "prism" | "bitnet" | "bitnet_b158" => ArchKind::Bonsai,
            "nemotron" | "nemotron_h" | "granite" | "granite4" | "smollm3" | "internlm3" | "exaone" | "seed_oss" => ArchKind::Llama,
            _ => ArchKind::Llama,
        }
    }

    fn from_gguf(g: &rad_gguf::GgufFile) -> Result<Self> {
        let arch_str = g.kv_str("general.architecture").unwrap_or("llama").to_string();
        let arch = Self::map_arch(&arch_str);
        let p = arch_str.as_str();
        let mut n_layer = g.kv_u64(&format!("{p}.block_count")).unwrap_or(32) as usize;
        let mut n_nextn_layers = 0usize;
        while n_layer > 1 && g.has_tensor(&format!("blk.{}.nextn.eh_proj.weight", n_layer - 1)) {
            n_layer -= 1;
            n_nextn_layers += 1;
        }
        while n_layer > 1 {
            let prefix = format!("blk.{}.", n_layer - 1);
            if g.tensors.keys().any(|k| k.starts_with(&prefix)) {
                break;
            }
            n_layer -= 1;
        }
        while g.has_tensor(&format!("blk.{}.nextn.eh_proj.weight", n_layer + n_nextn_layers)) {
            n_nextn_layers += 1;
        }
        let n_embd = g.kv_u64(&format!("{p}.embedding_length")).unwrap_or(2048) as usize;
        let n_ff = g.kv_u64(&format!("{p}.feed_forward_length")).unwrap_or(n_embd as u64 * 3) as usize;
        let n_head = g.kv_u64(&format!("{p}.attention.head_count")).unwrap_or(16) as usize;
        let kv_arr_opt = g.kv_u32_arr(&format!("{p}.attention.head_count_kv"));
        let n_head_kv = g
            .kv_u64(&format!("{p}.attention.head_count_kv"))
            .map(|v| v as usize)
            .or_else(|| {
                kv_arr_opt
                    .as_ref()
                    .and_then(|arr| arr.iter().copied().find(|&v| v > 0))
                    .map(|v| v as usize)
            })
            .unwrap_or(n_head);
        let head_dim = g
            .kv_u64(&format!("{p}.attention.key_length"))
            .map(|v| v as usize)
            .unwrap_or(n_embd / n_head.max(1));
        let rope_dim = g
            .kv_u64(&format!("{p}.rope.dimension_count"))
            .map(|v| v as usize)
            .unwrap_or(head_dim);
        let rope_full_head_split = arch == ArchKind::Lfm && (arch_str == "lfm3" || g.has_tensor("rope_freqs.weight"));
        let rope_dim_full = if rope_full_head_split { head_dim / 2 } else { rope_dim };
        let rope_theta = g.kv_f32(&format!("{p}.rope.freq_base")).unwrap_or(1000000.0);
        let rope_theta_local = g
            .kv_f32(&format!("{p}.rope.freq_base_local"))
            .or_else(|| g.kv_f32(&format!("{p}.rope.freq_base_swa")))
            .unwrap_or(if arch == ArchKind::Gemma || arch == ArchKind::Lfm { 10000.0 } else { rope_theta });
        let rms_eps = g.kv_f32(&format!("{p}.attention.layer_norm_rms_epsilon")).unwrap_or(1e-6);
        let post_norm_eps = if arch == ArchKind::MuseGlimmer { 1e-8 } else { rms_eps };
        let embed_rms_norm = arch == ArchKind::MuseGlimmer;
        let logit_scale = g.kv_f32(&format!("{p}.logit_scale")).unwrap_or(1.0);
        let qk_scale_factor = 1.0f32;
        let vocab_size = g
            .tensors
            .get("token_embd.weight")
            .map(|t| t.dims[1] as usize)
            .unwrap_or(151936);
        let has_qk_norm = (0..n_layer).any(|li| g.has_tensor(&format!("blk.{li}.attn_q_norm.weight")));
        let has_post_attn_norm = g.has_tensor("blk.0.post_attention_norm.weight");
        let has_post_ffn_norm = g.has_tensor("blk.0.post_ffw_norm.weight");
        let tie_word_embeddings = !g.has_tensor("output.weight");
        let rope_neox = !matches!(arch, ArchKind::Llama | ArchKind::Llama4 | ArchKind::Mistral | ArchKind::Mixtral | ArchKind::MuseGlimmer);
        let norm_weight_offset = if arch == ArchKind::Gemma || g.kv_bool(&format!("{p}.use_gemma_norm")).unwrap_or(false) { 1.0 } else { 0.0 };
        let embd_scale = if arch == ArchKind::Gemma { (n_embd as f32).sqrt() } else { 1.0 };
        let act_kind = if arch == ArchKind::Gemma { ActKind::GeGlu } else { ActKind::SwiGlu };
        let swa_window = g.kv_u64(&format!("{p}.attention.sliding_window")).unwrap_or(0) as usize;
        let swa_pat = g.kv_u64(&format!("{p}.attention.sliding_window_pattern")).unwrap_or(0) as usize;
        let mut layer_is_swa = vec![false; n_layer];
        let mut layer_no_rope = vec![false; n_layer];
        if let Some(swa_arr) = g.kv_bool_arr(&format!("{p}.attention.sliding_window_pattern")) {
            for (li, &v) in swa_arr.iter().enumerate().take(n_layer) {
                layer_is_swa[li] = v;
            }
        } else if swa_window > 0 {
            if swa_pat > 1 {
                for li in 0..n_layer {
                    layer_is_swa[li] = ((li + 1) % swa_pat) != 0;
                }
            } else if matches!(arch_str.as_str(), "gemma3" | "gemma4") {
                for li in 0..n_layer {
                    layer_is_swa[li] = ((li + 1) % 6) != 0;
                }
            } else if arch_str == "gemma2" {
                for li in 0..n_layer {
                    layer_is_swa[li] = (li % 2) == 0;
                }
            } else {
                layer_is_swa.fill(true);
            }
        }
        if arch == ArchKind::Llama4 {
            for li in 0..n_layer {
                layer_no_rope[li] = ((li + 1) % 4) == 0;
            }
        } else if arch == ArchKind::MuseGlimmer {
            for li in 0..n_layer {
                layer_no_rope[li] = !layer_is_swa[li];
            }
        }
        let attn_logit_softcap = g.kv_f32(&format!("{p}.attn_logit_softcapping")).unwrap_or(0.0);
        let final_logit_softcap = g.kv_f32(&format!("{p}.final_logit_softcapping")).unwrap_or(0.0);
        let n_expert = g.kv_u64(&format!("{p}.expert_count")).unwrap_or(0) as usize;
        let n_expert_used = g.kv_u64(&format!("{p}.expert_used_count")).unwrap_or(0) as usize;
        let n_ff_exp = g
            .kv_u64(&format!("{p}.expert_feed_forward_length"))
            .map(|v| v as usize)
            .unwrap_or(n_ff);
        let n_shared_expert = g.kv_u64(&format!("{p}.expert_shared_count")).unwrap_or(0) as usize;
        let n_ff_shared = g
            .kv_u64(&format!("{p}.expert_shared_feed_forward_length"))
            .map(|v| v as usize)
            .unwrap_or(n_ff_exp * n_shared_expert.max(1));
        let first_k_dense_replace = g.kv_u64(&format!("{p}.leading_dense_block_count")).unwrap_or(0) as usize;
        let moe_layer_step = g.kv_u64(&format!("{p}.interleave_moe_layer_step")).unwrap_or(1) as usize;
        let layer_is_moe = if n_expert > 0 && n_expert_used > 0 {
            let step = moe_layer_step.max(1);
            (0..n_layer).map(|li| li >= first_k_dense_replace && ((li - first_k_dense_replace) % step) == 0).collect()
        } else {
            Vec::new()
        };
        let n_ff_dense = g
            .kv_u64(&format!("{p}.dense_feed_forward_length"))
            .map(|v| v as usize)
            .unwrap_or(n_ff);
        let has_shared_expert_gate = (0..n_layer).any(|li| g.has_tensor(&format!("blk.{li}.ffn_gate_inp_shexp.weight")));
        let moe_gating_func = g.kv_u64(&format!("{p}.expert_gating_func")).unwrap_or(0);
        let moe_sigmoid_router = matches!(
            arch,
            ArchKind::DeepSeek | ArchKind::DeepSeek41 | ArchKind::Llama4 | ArchKind::Glm4 | ArchKind::GlmDsa | ArchKind::Glm5Next | ArchKind::MiniMax | ArchKind::Ernie5
        );
        let moe_router_mode = if moe_gating_func == 4 || arch == ArchKind::DeepSeek41 {
            2u8
        } else if moe_sigmoid_router {
            1u8
        } else {
            0u8
        };
        let moe_norm_topk = g.kv_bool(&format!("{p}.expert_weights_norm")).unwrap_or(!matches!(arch, ArchKind::Llama4));
        let moe_router_scale = g.kv_f32(&format!("{p}.expert_weights_scale")).unwrap_or(1.0);
        let q_lora_rank = g.kv_u64(&format!("{p}.attention.q_lora_rank")).unwrap_or(0) as usize;
        let kv_lora_rank = g.kv_u64(&format!("{p}.attention.kv_lora_rank")).unwrap_or(0) as usize;
        let o_groups = g.kv_u64(&format!("{p}.attention.output_group_count")).unwrap_or(0) as usize;
        let o_lora_rank = g.kv_u64(&format!("{p}.attention.output_lora_rank")).unwrap_or(0) as usize;
        let compress_ratios: Vec<usize> = g
            .kv_u32_arr(&format!("{p}.attention.compress_ratios"))
            .map(|a| a.into_iter().take(n_layer).map(|v| v as usize).collect())
            .unwrap_or_default();
        let compress_rope_theta = g
            .kv_f32(&format!("{p}.attention.compress_rope_freq_base"))
            .unwrap_or(rope_theta);
        let kv_source_layers: Vec<usize> = g
            .kv_u32_arr(&format!("{p}.attention.kv_source_layers"))
            .map(|a| a.into_iter().map(|v| v as usize).collect())
            .unwrap_or_default();
        let yarn_factor = g.kv_f32(&format!("{p}.rope.scaling.factor")).unwrap_or(1.0);
        let yarn_orig_ctx = g.kv_u64(&format!("{p}.rope.scaling.original_context_length")).unwrap_or(0) as usize;
        let engram_pad_token_id = g.kv_u64(&format!("{p}.engram.pad_token_id")).unwrap_or(2) as i32;
        let key_mla = g.kv_u64(&format!("{p}.attention.key_length_mla")).unwrap_or(0) as usize;
        let v_head_dim = g.kv_u64(&format!("{p}.attention.value_length_mla")).unwrap_or(head_dim as u64) as usize;
        let qk_rope_head_dim = if key_mla > 0 { rope_dim.min(key_mla) } else { 0 };
        let qk_nope_head_dim = key_mla.saturating_sub(qk_rope_head_dim);
        let hc_mult = g.kv_u64(&format!("{p}.hyper_connection.count")).unwrap_or(1) as usize;
        let hc_low_rank = g.kv_u64(&format!("{p}.hyper_connection.low_rank")).unwrap_or(0) as usize;
        let hc_sinkhorn_iters = g.kv_u64(&format!("{p}.hyper_connection.sinkhorn_iterations")).unwrap_or(20) as usize;
        let hc_eps = g.kv_f32(&format!("{p}.hyper_connection.epsilon")).unwrap_or(1e-6);
        let ple_layers = g
            .kv_u32_arr(&format!("{p}.ple.layers"))
            .map(|a| a.into_iter().map(|v| v as usize).collect())
            .unwrap_or_default();
        let ple_ngram_size = g.kv_u64(&format!("{p}.ple.ngram_size")).unwrap_or(0) as usize;
        let ple_dim = g.kv_u64(&format!("{p}.embedding_length_per_layer_input")).unwrap_or(0) as usize;
        let ple_conv_kernel = g.kv_u64(&format!("{p}.ple.conv_kernel")).unwrap_or(0) as usize;
        let kda_head_dim = g.kv_u64(&format!("{p}.kda.head_dim")).unwrap_or(0) as usize;
        let ssm_d_conv = g.kv_u64(&format!("{p}.ssm.conv_kernel")).unwrap_or(0) as usize;
        let ssm_state_size = g.kv_u64(&format!("{p}.ssm.state_size")).unwrap_or(0) as usize;
        let ssm_n_group = g.kv_u64(&format!("{p}.ssm.group_count")).unwrap_or(0) as usize;
        let ssm_dt_rank = g.kv_u64(&format!("{p}.ssm.time_step_rank")).unwrap_or(0) as usize;
        let ssm_inner_size = g.kv_u64(&format!("{p}.ssm.inner_size")).unwrap_or((ssm_state_size * ssm_dt_rank) as u64) as usize;
        let hadamard_block_size = g.kv_u64("prism.hadamard.block_size").unwrap_or(0) as usize;
        let gdn_v_grouped = g.kv_bool("prism.hadamard.gdn_v_grouped").unwrap_or(false);
        let conv_l_cache = g
            .kv_u64(&format!("{p}.shortconv.l_cache"))
            .map(|v| v as usize)
            .unwrap_or(if arch_str == "lfm3" { 7 } else if arch == ArchKind::Lfm { 3 } else { 0 });
        let mut layer_is_linear = vec![false; n_layer];
        if let Some(recr) = g.kv_bool_arr(&format!("{p}.attention.recurrent_layers")) {
            for (li, &v) in recr.iter().enumerate().take(n_layer) {
                layer_is_linear[li] = v;
            }
        } else if let Some(kv_arr) = kv_arr_opt {
            for (li, &v) in kv_arr.iter().enumerate().take(n_layer) {
                layer_is_linear[li] = v == 0;
            }
        } else if ssm_state_size > 0 {
            let full_int = g.kv_u64(&format!("{p}.full_attention_interval")).unwrap_or(4) as usize;
            for li in 0..n_layer {
                layer_is_linear[li] = full_int > 0 && ((li + 1) % full_int) != 0;
            }
        }
        let indexer_n_head = g.kv_u64(&format!("{p}.attention.indexer.head_count")).unwrap_or(0) as usize;
        let indexer_head_size = g.kv_u64(&format!("{p}.attention.indexer.key_length")).unwrap_or(0) as usize;
        let indexer_top_k = g.kv_u64(&format!("{p}.attention.indexer.top_k")).unwrap_or(0) as usize;
        let mut indexer_kpool = g.kv_u64(&format!("{p}.attention.indexer.kpool")).unwrap_or(0) as usize;
        if indexer_kpool == 0 {
            if let Some(cr) = g.kv_u32_arr(&format!("{p}.attention.compress_ratios")) {
                if let Some(&v) = cr.iter().find(|&&x| x > 0) {
                    indexer_kpool = v as usize;
                }
            }
        }
        if indexer_kpool == 0 {
            indexer_kpool = 1;
        }
        let swiglu_clamp = g
            .kv_f32(&format!("{p}.swiglu_clamp_exp"))
            .or_else(|| g.kv_f32_arr(&format!("{p}.swiglu_clamp_exp")).and_then(|a| a.first().copied()))
            .or_else(|| g.kv_f32(&format!("{p}.swiglu_clamp_shexp")))
            .or_else(|| g.kv_f32_arr(&format!("{p}.swiglu_clamp_shexp")).and_then(|a| a.first().copied()))
            .unwrap_or(0.0);
        let act_kind = if arch == ArchKind::DeepSeek41 && swiglu_clamp > 0.0 {
            ActKind::SwiGluClamped
        } else {
            act_kind
        };
        let swiglu_alpha = g.kv_f32(&format!("{p}.swiglu_alpha")).unwrap_or(1.0);
        let norm_weight_offset = if arch == ArchKind::Gemma || g.kv_bool(&format!("{p}.use_gemma_norm")).unwrap_or(false) { 1.0 } else { norm_weight_offset };
        let mut eos = Vec::new();
        if let Some(e) = g.kv_u64("tokenizer.ggml.eos_token_id") {
            eos.push(e as i32);
        }
        if let Some(e) = g.kv_u64("tokenizer.ggml.eot_token_id") {
            if !eos.contains(&(e as i32)) {
                eos.push(e as i32);
            }
        }
        if eos.is_empty() {
            eos.push(if matches!(arch, ArchKind::Qwen4 | ArchKind::Qwen4Moe) { 248046 } else if matches!(arch, ArchKind::Qwen3 | ArchKind::Qwen3Moe | ArchKind::Qwen2) { 151645 } else { 2 });
        } else if matches!(arch, ArchKind::Qwen4 | ArchKind::Qwen4Moe) && !eos.contains(&248046) {
            eos.push(248046);
        } else if arch == ArchKind::MuseGlimmer && !eos.contains(&200008) {
            eos.push(200008);
        }
        let pad_token_id = g.kv_u64("tokenizer.ggml.padding_token_id").unwrap_or(151643) as i32;
        Ok(Self {
            arch,
            arch_name: arch_str,
            n_layer,
            n_embd,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            vocab_size,
            rope_dim,
            rope_dim_full,
            rope_full_head_split,
            rope_theta,
            rope_theta_local,
            rope_neox,
            conv_l_cache,
            rms_eps,
            post_norm_eps,
            norm_weight_offset,
            embd_scale,
            embed_rms_norm,
            logit_scale,
            qk_scale_factor,
            act_kind,
            has_qk_norm,
            has_post_attn_norm,
            has_post_ffn_norm,
            tie_word_embeddings,
            swa_window,
            layer_is_swa,
            layer_no_rope,
            attn_logit_softcap,
            final_logit_softcap,
            n_expert,
            n_expert_used,
            n_ff_exp,
            n_shared_expert,
            n_ff_shared,
            moe_norm_topk,
            moe_sigmoid_router,
            moe_router_mode,
            moe_router_scale,
            first_k_dense_replace,
            moe_layer_step,
            layer_is_moe,
            n_ff_dense,
            has_shared_expert_gate,
            q_lora_rank,
            kv_lora_rank,
            o_groups,
            o_lora_rank,
            compress_ratios,
            compress_rope_theta,
            kv_source_layers,
            yarn_factor,
            yarn_orig_ctx,
            engram_pad_token_id,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            hc_mult,
            hc_low_rank,
            hc_sinkhorn_iters,
            hc_eps,
            ple_layers,
            ple_ngram_size,
            ple_dim,
            ple_conv_kernel,
            kda_head_dim,
            ssm_d_conv,
            ssm_state_size,
            ssm_n_group,
            ssm_dt_rank,
            ssm_inner_size,
            hadamard_block_size,
            gdn_v_grouped,
            layer_is_linear,
            indexer_n_head,
            indexer_head_size,
            indexer_top_k,
            indexer_kpool,
            swiglu_clamp,
            swiglu_alpha,
            eos_token_ids: eos,
            pad_token_id,
            n_nextn_layers,
            layer_prefix: "blk.".to_string(),
            weight_prefix: String::new(),
        })
    }

    fn from_hf(src: &WeightSource, st: &crate::safetensors::ShardedSafetensors, root_cfg: &serde_json::Value) -> Result<Self> {
        let tc = root_cfg.get("text_config").or_else(|| root_cfg.get("lm")).unwrap_or(root_cfg);
        let is_mistral_params = tc.get("n_layers").is_some() && tc.get("dim").is_some();
        let is_nemochonk = is_mistral_params
            && (tc.get("hybrid_layer_pattern").is_some()
                || tc.get("gdp").is_some()
                || tc.get("dsa").is_some()
                || tc.get("ffn_type").and_then(|v| v.as_str()) == Some("squared_relu"));
        let mt = tc
            .get("model_type")
            .or_else(|| root_cfg.get("model_type"))
            .and_then(|v| v.as_str())
            .unwrap_or(if is_nemochonk { "nemochonk" } else if is_mistral_params { "mistral" } else { "qwen3" });
        let arch = Self::map_arch(mt);
        let n_layer = tc
            .get("num_hidden_layers")
            .or_else(|| tc.get("n_layers"))
            .and_then(|v| v.as_u64())
            .ok_or_else(|| anyhow!("missing num_hidden_layers in config.json"))? as usize;
        let n_embd = tc
            .get("hidden_size")
            .or_else(|| tc.get("dim"))
            .and_then(|v| v.as_u64())
            .ok_or_else(|| anyhow!("missing hidden_size in config.json"))? as usize;
        let n_ff = tc
            .get("intermediate_size")
            .or_else(|| tc.get("hidden_dim"))
            .and_then(|v| v.as_u64())
            .unwrap_or(n_embd as u64 * 3) as usize;
        let n_head = tc
            .get("num_attention_heads")
            .or_else(|| tc.get("n_heads"))
            .and_then(|v| v.as_u64())
            .unwrap_or(16) as usize;
        let n_head_kv = tc
            .get("num_key_value_heads")
            .or_else(|| tc.get("n_kv_heads"))
            .and_then(|v| v.as_u64())
            .unwrap_or(n_head as u64) as usize;
        let head_dim = tc
            .get("head_dim")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(n_embd / n_head.max(1));
        let partial = tc
            .get("partial_rotary_factor")
            .or_else(|| tc.get("rope_parameters").and_then(|r| r.get("partial_rotary_factor")))
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0);
        let full_partial = tc
            .get("rope_parameters")
            .and_then(|r| r.get("full_attention"))
            .and_then(|f| f.get("partial_rotary_factor"))
            .and_then(|v| v.as_f64())
            .unwrap_or(partial);
        let rope_dim = tc
            .get("rotary_dim")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or_else(|| ((head_dim as f64) * partial).round() as usize);
        let rope_dim_full = tc
            .get("rotary_dim")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or_else(|| ((head_dim as f64) * full_partial).round() as usize);
        let rope_full_head_split = arch == ArchKind::Lfm && full_partial < 0.999;
        let rope_theta = tc
            .get("rope_theta")
            .and_then(|v| v.as_f64())
            .or_else(|| tc.get("rope_parameters").and_then(|r| r.get("full_attention")).and_then(|f| f.get("rope_theta")).and_then(|v| v.as_f64()))
            .or_else(|| tc.get("rope_parameters").and_then(|r| r.get("rope_theta")).and_then(|v| v.as_f64()))
            .unwrap_or(1000000.0) as f32;
        let rope_theta_local = tc
            .get("rope_local_base_freq")
            .and_then(|v| v.as_f64())
            .or_else(|| tc.get("rope_parameters").and_then(|r| r.get("sliding_attention")).and_then(|s| s.get("rope_theta")).and_then(|v| v.as_f64()))
            .unwrap_or(if arch == ArchKind::Gemma || arch == ArchKind::Lfm { 10000.0 } else { rope_theta as f64 }) as f32;
        let rms_eps = tc
            .get("rms_norm_eps")
            .or_else(|| tc.get("norm_eps"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-6) as f32;
        let post_norm_eps = tc
            .get("post_norm_eps")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(if arch == ArchKind::MuseGlimmer { 1e-8 } else { rms_eps });
        let embed_rms_norm = arch == ArchKind::MuseGlimmer;
        let logit_scale = tc
            .get("output_multiplier")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(1.0);
        let qk_scale_factor = tc
            .get("qk_scale_factor")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(1.0);
        let conv_l_cache = tc
            .get("conv_L_cache")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(if mt == "lfm3" { 7 } else if arch == ArchKind::Lfm { 3 } else { 0 });
        let vocab_size = tc["vocab_size"].as_u64().unwrap_or(151936) as usize;
        let weight_prefix = if src.has_tensor("model.language_model.embed_tokens.weight") {
            "model.language_model.".to_string()
        } else if src.has_tensor("language_model.model.embed_tokens.weight") {
            "language_model.model.".to_string()
        } else if src.has_tensor("language_model.embed_tokens.weight") {
            "language_model.".to_string()
        } else if src.has_tensor("model.embed_tokens.weight") {
            "model.".to_string()
        } else if src.has_tensor("lm.embed_tokens.weight") {
            "lm.".to_string()
        } else {
            String::new()
        };
        let layer_prefix = format!("{weight_prefix}layers.");
        let has_qk_norm = arch == ArchKind::MuseGlimmer
            || (0..n_layer.min(8)).any(|i| st.has_tensor(&format!("{layer_prefix}{i}.self_attn.q_norm.weight")));
        let has_post_attn_norm = st.has_tensor(&format!("{layer_prefix}0.pre_feedforward_layernorm.weight"));
        let has_post_ffn_norm = st.has_tensor(&format!("{layer_prefix}0.post_feedforward_layernorm.weight"));
        let tie_word_embeddings = tc
            .get("tie_word_embeddings")
            .or_else(|| root_cfg.get("tie_word_embeddings"))
            .and_then(|v| v.as_bool())
            .unwrap_or_else(|| {
                !src.has_tensor("lm_head.weight")
                    && !src.has_tensor("language_model.lm_head.weight")
                    && !src.has_tensor("model.language_model.lm_head.weight")
            });
        let norm_weight_offset = if src.jang_norm_plus1_applied() {
            0.0
        } else if matches!(arch, ArchKind::Gemma | ArchKind::Qwen4 | ArchKind::Qwen4Moe)
            || matches!(mt, "qwen3_5" | "qwen3_5_text" | "qwen3_5_moe" | "qwen3_5_moe_text")
            || tc.get("use_gemma_norm").and_then(|v| v.as_bool()).unwrap_or(false)
            || tc.get("layernorm_zero_centered_gamma").and_then(|v| v.as_bool()).unwrap_or(false)
        {
            1.0
        } else {
            0.0
        };
        let embd_scale = if arch == ArchKind::Gemma { (n_embd as f32).sqrt() } else { 1.0 };
        let act_kind = match tc
            .get("hidden_act")
            .or_else(|| tc.get("hidden_activation"))
            .or_else(|| tc.get("ffn_type"))
            .and_then(|v| v.as_str())
            .unwrap_or("silu")
        {
            "gelu" | "gelu_pytorch_tanh" | "gelu_new" => ActKind::GeGlu,
            "situ" => ActKind::Situ,
            "squared_relu" => ActKind::SquaredReluClamped,
            _ => ActKind::SwiGlu,
        };
        let swa_window = tc.get("sliding_window").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let mut layer_is_swa = vec![false; n_layer];
        let mut layer_no_rope = vec![false; n_layer];
        if let Some(lt) = tc.get("layer_types").and_then(|v| v.as_array()) {
            for (li, entry) in lt.iter().enumerate().take(n_layer) {
                if let Some(s) = entry.as_str() {
                    layer_is_swa[li] = s.contains("sliding");
                }
            }
        } else if swa_window > 0 {
            let pat = tc.get("sliding_window_pattern").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            if pat > 1 {
                for li in 0..n_layer {
                    layer_is_swa[li] = ((li + 1) % pat) != 0;
                }
            } else if matches!(mt, "gemma3" | "gemma3_text" | "gemma4" | "gemma4_text") {
                for li in 0..n_layer {
                    layer_is_swa[li] = ((li + 1) % 6) != 0;
                }
            } else if mt == "gemma2" {
                for li in 0..n_layer {
                    layer_is_swa[li] = (li % 2) == 0;
                }
            } else {
                layer_is_swa.fill(true);
            }
        }
        if tc.get("nope").and_then(|v| v.as_str()) == Some("nope") {
            layer_no_rope.fill(true);
        } else if let Some(lrt) = tc.get("layer_rope_theta").and_then(|v| v.as_array()) {
            for (li, entry) in lrt.iter().enumerate().take(n_layer) {
                if let Some(v) = entry.as_f64() {
                    layer_no_rope[li] = v == 0.0;
                }
            }
        } else if let Some(nrl) = tc.get("no_rope_layers").and_then(|v| v.as_array()) {
            for (li, entry) in nrl.iter().enumerate().take(n_layer) {
                if let Some(v) = entry.as_i64() {
                    layer_no_rope[li] = v == 0;
                }
            }
        } else if arch == ArchKind::Llama4 {
            let step = tc.get("no_rope_layer_interval").and_then(|v| v.as_u64()).unwrap_or(4) as usize;
            if step > 0 {
                for li in 0..n_layer {
                    layer_no_rope[li] = ((li + 1) % step) == 0;
                }
            }
        } else if arch == ArchKind::MuseGlimmer {
            for li in 0..n_layer {
                layer_no_rope[li] = !layer_is_swa[li];
            }
        }
        let attn_logit_softcap = tc.get("attn_logit_softcapping").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
        let final_logit_softcap = tc.get("final_logit_softcapping").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
        let moe_obj = tc.get("moe");
        let n_expert = tc
            .get("num_experts")
            .or_else(|| tc.get("num_local_experts"))
            .or_else(|| tc.get("n_routed_experts"))
            .or_else(|| moe_obj.and_then(|m| m.get("num_experts")))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let n_expert_used = tc
            .get("num_experts_per_tok")
            .or_else(|| tc.get("top_k"))
            .or_else(|| moe_obj.and_then(|m| m.get("num_experts_per_tok")))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let n_ff_exp = tc
            .get("moe_intermediate_size")
            .or_else(|| tc.get("intermediate_size_mlp"))
            .or_else(|| moe_obj.and_then(|m| m.get("expert_hidden_dim")))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(n_ff);
        let n_shared_expert = tc
            .get("n_shared_experts")
            .or_else(|| moe_obj.and_then(|m| m.get("num_shared_experts")))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let n_ff_shared = tc
            .get("shared_expert_intermediate_size")
            .or_else(|| tc.get("shared_intermediate_size"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(n_ff_exp * n_shared_expert.max(1));
        let n_ff_dense = tc
            .get("dense_intermediate_size")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(n_ff);
        let first_k_dense_replace = tc.get("first_k_dense_replace").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let moe_layer_step = tc
            .get("interleave_moe_layer_step")
            .or_else(|| tc.get("decoder_sparse_step"))
            .and_then(|v| v.as_u64())
            .unwrap_or(1) as usize;
        let hybrid_pat = tc.get("hybrid_layer_pattern").and_then(|v| v.as_str());
        let layer_is_moe = if let Some(pat) = hybrid_pat {
            pat.chars().take(n_layer).map(|c| c == 'E').collect()
        } else if let Some(arr) = tc.get("moe_layer_freq").and_then(|v| v.as_array()) {
            arr.iter().take(n_layer).map(|v| v.as_i64().unwrap_or(0) != 0).collect()
        } else if n_expert > 0 && n_expert_used > 0 {
            let step = moe_layer_step.max(1);
            (0..n_layer).map(|li| li >= first_k_dense_replace && ((li - first_k_dense_replace) % step) == 0).collect()
        } else {
            Vec::new()
        };
        let has_shared_expert_gate = st.has_tensor(&format!("{layer_prefix}0.mlp.shared_expert_gate.weight"));
        let moe_norm_topk = tc
            .get("norm_topk_prob")
            .and_then(|v| v.as_bool())
            .unwrap_or(!matches!(arch, ArchKind::Llama4));
        let moe_sigmoid_router = tc
            .get("scoring_func")
            .and_then(|v| v.as_str())
            .map(|s| s == "sigmoid")
            .or_else(|| {
                moe_obj
                    .and_then(|m| m.get("renorm_strategy"))
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_ascii_lowercase().contains("sigmoid"))
            })
            .unwrap_or(matches!(
                arch,
                ArchKind::DeepSeek | ArchKind::DeepSeek41 | ArchKind::Llama4 | ArchKind::Glm4 | ArchKind::GlmDsa | ArchKind::Glm5Next | ArchKind::MiniMax | ArchKind::Ernie5 | ArchKind::NemoChonk
            ));
        let moe_router_mode = if arch == ArchKind::DeepSeek41 {
            2u8
        } else if moe_sigmoid_router {
            1u8
        } else {
            0u8
        };
        let moe_router_scale = tc
            .get("routed_scaling_factor")
            .or_else(|| moe_obj.and_then(|m| m.get("routed_scale")))
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0) as f32;
        let q_lora_rank = tc.get("q_lora_rank").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let kv_lora_rank = tc.get("kv_lora_rank").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let o_groups = tc.get("o_groups").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let o_lora_rank = tc.get("o_lora_rank").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let compress_ratios: Vec<usize> = tc
            .get("compress_ratios")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().take(n_layer).filter_map(|x| x.as_u64().map(|u| u as usize)).collect())
            .unwrap_or_default();
        let compress_rope_theta = tc.get("compress_rope_theta").and_then(|v| v.as_f64()).unwrap_or(rope_theta as f64) as f32;
        let kv_source_layers: Vec<usize> = tc
            .get("kv_source_layer_ids")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_u64().map(|u| u as usize)).collect())
            .unwrap_or_default();
        let yarn_factor = tc.get("rope_scaling").and_then(|r| r.get("factor")).and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
        let yarn_orig_ctx = tc.get("rope_scaling").and_then(|r| r.get("original_max_position_embeddings")).and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let engram_pad_token_id = tc.get("pad_token_id").or_else(|| root_cfg.get("pad_token_id")).and_then(|v| v.as_i64()).unwrap_or(2) as i32;
        let qk_nope_head_dim = tc.get("qk_nope_head_dim").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let qk_rope_head_dim = tc.get("qk_rope_head_dim").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let v_head_dim = tc.get("v_head_dim").and_then(|v| v.as_u64()).unwrap_or(head_dim as u64) as usize;
        let hc_mult = tc
            .get("hc_mult")
            .or_else(|| tc.get("mhc_streams"))
            .or_else(|| tc.get("hc_count"))
            .or_else(|| tc.get("residual").and_then(|r| r.get("wide_residual")).and_then(|w| w.get("num_residuals")))
            .and_then(|v| v.as_u64())
            .unwrap_or(1) as usize;
        let hc_low_rank = tc
            .get("hc_low_rank")
            .or_else(|| tc.get("hc_lowrank"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let hc_sinkhorn_iters = tc.get("hc_sinkhorn_iters").and_then(|v| v.as_u64()).unwrap_or(20) as usize;
        let hc_eps = tc.get("hc_eps").and_then(|v| v.as_f64()).unwrap_or(1e-6) as f32;
        let ple_layers = if let Some(a) = tc.get("ple_layers").and_then(|v| v.as_array()) {
            a.iter().filter_map(|x| x.as_u64().map(|u| u as usize)).collect()
        } else if let Some(a) = tc.get("ple_layer_ids").and_then(|v| v.as_array()) {
            a.iter().filter_map(|x| x.as_u64().and_then(|u| u.checked_sub(1)).map(|u| u as usize)).collect()
        } else {
            Vec::new()
        };
        let ple_ngram_size = tc
            .get("ple_ngram_size")
            .or_else(|| tc.get("ngram_size"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let ple_dim = tc
            .get("embedding_length_per_layer_input")
            .or_else(|| tc.get("ple_dim"))
            .or_else(|| tc.get("ple_embed_dim"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let ple_conv_kernel = tc
            .get("ple_conv_kernel")
            .or_else(|| tc.get("ple_conv_kernel_size"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let gdp_obj = tc.get("gdp");
        let kda_head_dim = tc
            .get("kda_head_dim")
            .or_else(|| tc.get("linear_key_head_dim"))
            .or_else(|| gdp_obj.and_then(|g| g.get("qk_head_dim")))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let ssm_d_conv = tc
            .get("conv_kernel")
            .or_else(|| tc.get("linear_conv_kernel_dim"))
            .or_else(|| gdp_obj.and_then(|g| g.get("conv_kernel_size")))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let ssm_state_size = tc
            .get("linear_key_head_dim")
            .or_else(|| tc.get("linear_value_head_dim"))
            .or_else(|| gdp_obj.and_then(|g| g.get("v_head_dim")))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let ssm_n_group = tc
            .get("linear_num_key_heads")
            .or_else(|| gdp_obj.and_then(|g| g.get("n_qk_heads")))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let ssm_dt_rank = tc
            .get("linear_num_value_heads")
            .or_else(|| gdp_obj.and_then(|g| g.get("n_v_heads")))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let ssm_inner_size = ssm_state_size * ssm_dt_rank;
        let hadamard_block_size = 0usize;
        let gdn_v_grouped = false;
        let mut layer_is_linear = vec![false; n_layer];
        if let Some(pat) = hybrid_pat {
            for (li, ch) in pat.chars().enumerate().take(n_layer) {
                layer_is_linear[li] = ch == 'M';
            }
        } else if let Some(lt) = tc.get("layer_types").and_then(|v| v.as_array()) {
            for (li, entry) in lt.iter().enumerate().take(n_layer) {
                if let Some(s) = entry.as_str() {
                    layer_is_linear[li] = s.contains("linear") || s.contains("kda") || s.contains("conv");
                }
            }
        } else if ssm_state_size > 0 {
            let full_int = tc.get("full_attention_interval").and_then(|v| v.as_u64()).unwrap_or(4) as usize;
            for li in 0..n_layer {
                layer_is_linear[li] = full_int > 0 && ((li + 1) % full_int) != 0;
            }
        }
        let dsa_obj = tc.get("dsa");
        let indexer_n_head = tc
            .get("index_n_heads")
            .or_else(|| tc.get("indexer_n_heads"))
            .or_else(|| tc.get("indexer_n_head"))
            .or_else(|| dsa_obj.and_then(|d| d.get("n_heads")))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let indexer_head_size = tc
            .get("index_head_dim")
            .or_else(|| tc.get("indexer_head_dim"))
            .or_else(|| tc.get("indexer_head_size"))
            .or_else(|| dsa_obj.and_then(|d| d.get("head_dim")))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let indexer_top_k = tc
            .get("index_topk")
            .or_else(|| tc.get("indexer_budget"))
            .or_else(|| tc.get("indexer_top_k"))
            .or_else(|| dsa_obj.and_then(|d| d.get("topk")))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let indexer_kpool = tc
            .get("indexer_kpool")
            .or_else(|| tc.get("indexer_compress_ratio"))
            .and_then(|v| v.as_u64())
            .unwrap_or(1) as usize;
        let swiglu_clamp = tc
            .get("swiglu_clamp")
            .or_else(|| tc.get("swiglu_limit"))
            .or_else(|| tc.get("squared_relu_tanh_clamp_scale"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as f32;
        let swiglu_alpha = tc.get("swiglu_alpha").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
        let mut eos = Vec::new();
        if let Some(ev) = tc.get("eos_token_id").or_else(|| root_cfg.get("eos_token_id")) {
            if let Some(id) = ev.as_i64() {
                eos.push(id as i32);
            } else if let Some(arr) = ev.as_array() {
                for x in arr {
                    if let Some(id) = x.as_i64() {
                        eos.push(id as i32);
                    }
                }
            }
        }
        if eos.is_empty() {
            eos.push(if matches!(arch, ArchKind::Qwen4 | ArchKind::Qwen4Moe) { 248046 } else if matches!(arch, ArchKind::Qwen3 | ArchKind::Qwen3Moe | ArchKind::Qwen2) { 151645 } else { 2 });
        } else if matches!(arch, ArchKind::Qwen4 | ArchKind::Qwen4Moe) && !eos.contains(&248046) {
            eos.push(248046);
        } else if arch == ArchKind::MuseGlimmer && !eos.contains(&200008) {
            eos.push(200008);
        }
        let pad_token_id = tc
            .get("pad_token_id")
            .or_else(|| root_cfg.get("pad_token_id"))
            .and_then(|v| v.as_i64())
            .unwrap_or(151643) as i32;
        let mut n_nextn_layers = tc
            .get("num_nextn_predict_layers")
            .or_else(|| tc.get("mtp_num_hidden_layers"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        if n_nextn_layers == 0
            && (st.has_tensor("mtp.fc_embedding.weight") || st.has_tensor("mtp.fc.weight"))
        {
            n_nextn_layers = 1;
        }
        Ok(Self {
            arch,
            arch_name: mt.to_string(),
            n_layer,
            n_embd,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            vocab_size,
            rope_dim,
            rope_dim_full,
            rope_full_head_split,
            rope_theta,
            rope_theta_local,
            rope_neox: true,
            conv_l_cache,
            rms_eps,
            post_norm_eps,
            norm_weight_offset,
            embd_scale,
            embed_rms_norm,
            logit_scale,
            qk_scale_factor,
            act_kind,
            has_qk_norm,
            has_post_attn_norm,
            has_post_ffn_norm,
            tie_word_embeddings,
            swa_window,
            layer_is_swa,
            layer_no_rope,
            attn_logit_softcap,
            final_logit_softcap,
            n_expert,
            n_expert_used,
            n_ff_exp,
            n_shared_expert,
            n_ff_shared,
            moe_norm_topk,
            moe_sigmoid_router,
            moe_router_mode,
            moe_router_scale,
            first_k_dense_replace,
            moe_layer_step,
            layer_is_moe,
            n_ff_dense,
            has_shared_expert_gate,
            q_lora_rank,
            kv_lora_rank,
            o_groups,
            o_lora_rank,
            compress_ratios,
            compress_rope_theta,
            kv_source_layers,
            yarn_factor,
            yarn_orig_ctx,
            engram_pad_token_id,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            hc_mult,
            hc_low_rank,
            hc_sinkhorn_iters,
            hc_eps,
            ple_layers,
            ple_ngram_size,
            ple_dim,
            ple_conv_kernel,
            kda_head_dim,
            ssm_d_conv,
            ssm_state_size,
            ssm_n_group,
            ssm_dt_rank,
            ssm_inner_size,
            hadamard_block_size,
            gdn_v_grouped,
            layer_is_linear,
            indexer_n_head,
            indexer_head_size,
            indexer_top_k,
            indexer_kpool,
            swiglu_clamp,
            swiglu_alpha,
            eos_token_ids: eos,
            pad_token_id,
            n_nextn_layers,
            layer_prefix,
            weight_prefix,
        })
    }

    pub fn from_radfile(r: &crate::weights::radfile::RadFile) -> Result<Self> {
        let arch_raw = if !r.header.arch_id.is_empty() {
            r.header.arch_id.as_str()
        } else {
            r.kv_str_first(&[
                "general.architecture",
                "text_config.model_type",
                "model_type",
            ])
            .unwrap_or("llama")
        };
        let arch_name = arch_raw.to_ascii_lowercase();
        let arch = Self::map_arch(&arch_name);

        let n_layer = r
            .kv_int_first(&[
                "n_layers",
                "text_config.num_hidden_layers",
                "num_hidden_layers",
                &format!("{arch_name}.block_count"),
            ])
            .map(|v| v as usize)
            .unwrap_or_else(|| {
                let mut mx = 0usize;
                for e in &r.entries {
                    if let Some(rest) = e.name.strip_prefix("blk.") {
                        if let Some(dot) = rest.find('.') {
                            if let Ok(idx) = rest[..dot].parse::<usize>() {
                                mx = mx.max(idx + 1);
                            }
                        }
                    }
                }
                mx.max(1)
            });

        let n_embd = r
            .kv_int_first(&[
                "n_embd",
                "text_config.hidden_size",
                "hidden_size",
                &format!("{arch_name}.embedding_length"),
            ])
            .unwrap_or(2048) as usize;

        let n_ff = r
            .kv_int_first(&[
                "n_ff",
                "text_config.intermediate_size",
                "intermediate_size",
                "text_config.moe_intermediate_size",
                "moe_intermediate_size",
                &format!("{arch_name}.feed_forward_length"),
            ])
            .unwrap_or((n_embd * 3) as i64) as usize;

        let n_head = r
            .kv_int_first(&[
                "n_head",
                "text_config.num_attention_heads",
                "num_attention_heads",
                &format!("{arch_name}.attention.head_count"),
            ])
            .unwrap_or(16) as usize;

        let n_head_kv = r
            .kv_int_first(&[
                "n_head_kv",
                "text_config.num_key_value_heads",
                "num_key_value_heads",
                &format!("{arch_name}.attention.head_count_kv"),
            ])
            .unwrap_or(n_head as i64) as usize;

        let head_dim = r
            .kv_int_first(&[
                "head_dim",
                "text_config.head_dim",
                &format!("{arch_name}.attention.key_length"),
            ])
            .map(|v| v as usize)
            .unwrap_or_else(|| if n_head > 0 { n_embd / n_head } else { 128 });

        let vocab_size = r
            .kv_int_first(&["n_vocab", "text_config.vocab_size", "vocab_size"])
            .map(|v| v as usize)
            .or_else(|| r.vocab.as_ref().map(|v| v.tokens.len()))
            .or_else(|| r.entry("token_embd.weight").and_then(|e| e.shape.first().copied()))
            .unwrap_or(32000);

        let partial_rotary = r
            .kv_f64_first(&[
                "rope_parameters.partial_rotary_factor",
                "text_config.rope_parameters.partial_rotary_factor",
                "partial_rotary_factor",
                "text_config.partial_rotary_factor",
            ])
            .unwrap_or(1.0);
        let rope_dim = r
            .kv_int_first(&[
                "rope_dim",
                "rope.dimension_count",
                &format!("{arch_name}.rope.dimension_count"),
            ])
            .map(|v| v as usize)
            .unwrap_or_else(|| {
                let d = ((head_dim as f64) * partial_rotary).round() as usize;
                if d > 0 && d <= head_dim { d } else { head_dim }
            });
        let rope_dim_full = r
            .kv_int_first(&[
                "rope_dim_full",
                "rope_parameters.full_attention.head_dim",
                "text_config.rope_parameters.full_attention.head_dim",
            ])
            .map(|v| v as usize)
            .unwrap_or(rope_dim);
        let rope_full_head_split = arch == ArchKind::Gemma || arch == ArchKind::MuseGlimmer;

        let rope_theta = r
            .kv_f64_first(&[
                "rope_theta",
                "rope_parameters.full_attention.rope_theta",
                "text_config.rope_parameters.full_attention.rope_theta",
                "rope_parameters.rope_theta",
                "text_config.rope_parameters.rope_theta",
                "text_config.rope_theta",
                &format!("{arch_name}.rope.freq_base"),
            ])
            .unwrap_or(1_000_000.0) as f32;

        let rope_theta_local = r
            .kv_f64_first(&[
                "rope_theta_local",
                "rope_parameters.sliding_attention.rope_theta",
                "text_config.rope_parameters.sliding_attention.rope_theta",
                "rope_local_base_freq",
                "text_config.rope_local_base_freq",
            ])
            .unwrap_or(rope_theta as f64) as f32;

        let rms_eps = r
            .kv_f64_first(&[
                "rms_eps",
                "rms_norm_eps",
                "text_config.rms_norm_eps",
                &format!("{arch_name}.attention.layer_norm_rms_epsilon"),
            ])
            .unwrap_or(1e-6) as f32;

        let post_norm_eps = r
            .kv_f64_first(&["post_norm_eps", "text_config.post_norm_eps"])
            .unwrap_or(rms_eps as f64) as f32;

        let norm_weight_offset = if arch == ArchKind::Gemma { 1.0 } else { 0.0 };

        let embd_scale = if arch == ArchKind::Gemma {
            (n_embd as f32).sqrt()
        } else {
            r.kv_f64_first(&["embedding_multiplier", "text_config.embedding_multiplier"])
                .unwrap_or(1.0) as f32
        };

        let logit_scale = r
            .kv_f64_first(&[
                "output_multiplier",
                "text_config.output_multiplier",
                "logit_scale",
                "text_config.logit_scale",
            ])
            .unwrap_or(1.0) as f32;

        let qk_scale_factor = r
            .kv_f64_first(&["qk_scale_factor", "text_config.qk_scale_factor"])
            .unwrap_or(1.0) as f32;

        let hidden_act = r
            .kv_str_first(&[
                "hidden_act",
                "hidden_activation",
                "text_config.hidden_act",
                "text_config.hidden_activation",
            ])
            .unwrap_or("")
            .to_ascii_lowercase();
        let act_kind = if arch == ArchKind::Gemma || hidden_act.contains("gelu") {
            ActKind::GeGlu
        } else if hidden_act.contains("situ") {
            ActKind::Situ
        } else if hidden_act.contains("relu2") || hidden_act.contains("squared_relu") {
            ActKind::SquaredReluClamped
        } else {
            ActKind::SwiGlu
        };

        let has_qk_norm = arch == ArchKind::MuseGlimmer
            || r.has_tensor("blk.0.attn_q_norm.weight")
            || (n_layer > 1 && r.has_tensor(&format!("blk.{}.attn_q_norm.weight", n_layer - 1)));
        let has_post_attn_norm = arch == ArchKind::MuseGlimmer
            || arch == ArchKind::Gemma
            || r.has_tensor("blk.0.post_attention_norm.weight")
            || r.has_tensor("blk.0.attn_post.weight");
        let has_post_ffn_norm = arch == ArchKind::MuseGlimmer
            || arch == ArchKind::Gemma
            || r.has_tensor("blk.0.post_ffw_norm.weight")
            || r.has_tensor("blk.0.ffn_post.weight");

        let tie_word_embeddings = r
            .kv_bool_first(&["tie_word_embeddings", "text_config.tie_word_embeddings"])
            .unwrap_or_else(|| !r.has_tensor("output.weight"));

        let swa_window = r
            .kv_int_first(&[
                "sliding_window",
                "text_config.sliding_window",
                &format!("{arch_name}.attention.sliding_window"),
            ])
            .unwrap_or(0) as usize;

        let lt_list = r.kv_str_list(&["layer_types", "text_config.layer_types"]);
        let mut layer_is_swa = vec![false; n_layer];
        let mut layer_is_linear = vec![false; n_layer];
        if !lt_list.is_empty() {
            for (li, s) in lt_list.iter().enumerate().take(n_layer) {
                let lo = s.to_ascii_lowercase();
                if lo.contains("sliding") || lo.contains("swa") || lo.contains("local") {
                    layer_is_swa[li] = true;
                }
                if lo.contains("linear") || lo.contains("gdn") || lo.contains("kda") || lo.contains("ssm") {
                    layer_is_linear[li] = true;
                }
            }
        } else {
            let full_int = r
                .kv_int_first(&[
                    "full_attention_interval",
                    "text_config.full_attention_interval",
                    "qwen4exp.full_attention_interval",
                ])
                .unwrap_or(0) as usize;
            if full_int > 1 {
                let is_gdn_family = matches!(arch, ArchKind::Qwen4 | ArchKind::Qwen4Moe | ArchKind::Qwen3 | ArchKind::Qwen3Moe)
                    || r.has_tensor("blk.0.ssm_conv1d.weight");
                for li in 0..n_layer {
                    if ((li + 1) % full_int) != 0 {
                        if is_gdn_family {
                            layer_is_linear[li] = true;
                        } else if swa_window > 0 {
                            layer_is_swa[li] = true;
                        }
                    }
                }
            } else {
                for li in 0..n_layer {
                    if r.has_tensor(&format!("blk.{li}.ssm_conv1d.weight")) {
                        layer_is_linear[li] = true;
                    }
                }
            }
        }

        let mut layer_no_rope = vec![false; n_layer];
        let lrt_strs = r.kv_str_list(&["layer_rope_theta", "text_config.layer_rope_theta"]);
        if !lrt_strs.is_empty() {
            for (li, s) in lrt_strs.iter().enumerate().take(n_layer) {
                if let Ok(v) = s.parse::<f64>() {
                    if v == 0.0 {
                        layer_no_rope[li] = true;
                    }
                }
            }
        } else if arch == ArchKind::MuseGlimmer {
            for li in 0..n_layer {
                layer_no_rope[li] = !layer_is_swa[li];
            }
        }
        let embed_rms_norm = arch == ArchKind::MuseGlimmer;

        let attn_logit_softcap = r
            .kv_f64_first(&[
                "attn_logit_softcapping",
                "text_config.attn_logit_softcapping",
            ])
            .unwrap_or(0.0) as f32;
        let final_logit_softcap = r
            .kv_f64_first(&[
                "final_logit_softcapping",
                "text_config.final_logit_softcapping",
            ])
            .unwrap_or(0.0) as f32;

        let n_expert = r
            .kv_int_first(&[
                "n_expert",
                "text_config.num_experts",
                "num_experts",
                "text_config.n_routed_experts",
                "n_routed_experts",
                "qwen4exp.n_expert",
            ])
            .unwrap_or(0) as usize;
        let n_expert_used = r
            .kv_int_first(&[
                "n_expert_used",
                "text_config.num_experts_per_tok",
                "num_experts_per_tok",
                "qwen4exp.n_expert_used",
            ])
            .unwrap_or(0) as usize;
        let n_ff_exp = r
            .kv_int_first(&[
                "n_ff_exp",
                "text_config.moe_intermediate_size",
                "moe_intermediate_size",
                "qwen4exp.n_ff_exp",
            ])
            .map(|v| v as usize)
            .unwrap_or(n_ff);
        let n_shared_expert = r
            .kv_int_first(&[
                "n_expert_shared",
                "text_config.n_shared_experts",
                "n_shared_experts",
            ])
            .map(|v| v as usize)
            .unwrap_or_else(|| {
                if r.has_tensor("blk.0.ffn_gate_shexp.weight")
                    || r.has_tensor("blk.0.ffn_gate_up_shexp.weight")
                {
                    1
                } else {
                    0
                }
            });
        let n_ff_shared = r
            .kv_int_first(&[
                "n_ff_shared",
                "text_config.shared_expert_intermediate_size",
                "shared_expert_intermediate_size",
                "qwen4exp.n_ff_shared",
            ])
            .map(|v| v as usize)
            .unwrap_or_else(|| {
                if let Ok(sh) = r.tensor_shape("blk.0.ffn_gate_shexp.weight") {
                    sh[0]
                } else if n_shared_expert > 0 {
                    n_ff_exp
                } else {
                    0
                }
            });
        let has_shared_expert_gate = r.has_tensor("blk.0.ffn_gate_inp_shexp.weight");
        let moe_norm_topk = r
            .kv_bool_first(&["norm_topk_prob", "text_config.norm_topk_prob"])
            .unwrap_or(matches!(
                arch,
                ArchKind::Qwen4Moe | ArchKind::Qwen3Moe | ArchKind::DeepSeek | ArchKind::DeepSeek41
            ));
        let moe_sigmoid_router = r
            .kv_str_first(&["scoring_func", "text_config.scoring_func"])
            .map(|s| s.eq_ignore_ascii_case("sigmoid"))
            .unwrap_or(matches!(arch, ArchKind::DeepSeek | ArchKind::DeepSeek41));
        let moe_router_scale = r
            .kv_f64_first(&["routed_scaling_factor", "text_config.routed_scaling_factor"])
            .unwrap_or(1.0) as f32;
        let first_k_dense_replace = r
            .kv_int_first(&["first_k_dense_replace", "text_config.first_k_dense_replace"])
            .unwrap_or(0) as usize;
        let moe_layer_step = r
            .kv_int_first(&["decoder_sparse_step", "text_config.decoder_sparse_step"])
            .unwrap_or(1)
            .max(1) as usize;
        let mut layer_is_moe = Vec::new();
        if n_expert > 0 {
            layer_is_moe = (0..n_layer)
                .map(|li| {
                    r.has_tensor(&format!("blk.{li}.ffn_gate_inp.weight"))
                        || (li >= first_k_dense_replace && ((li - first_k_dense_replace) % moe_layer_step) == 0)
                })
                .collect();
        }

        let hc_mult = r
            .kv_int_first(&[
                "qwen4exp.hc_count",
                "hc_count",
                "text_config.hc_count",
                "text_config.num_hyper_connections",
                "num_hyper_connections",
            ])
            .unwrap_or(1)
            .max(1) as usize;
        let hc_low_rank = r
            .kv_int_first(&[
                "qwen4exp.hc_lowrank",
                "hc_lowrank",
                "text_config.hc_lowrank",
                "text_config.hc_low_rank",
            ])
            .unwrap_or(0) as usize;
        let hc_sinkhorn_iters = r
            .kv_int_first(&["qwen4exp.hc_sinkhorn_iters", "hc_sinkhorn_iters"])
            .unwrap_or(0) as usize;
        let hc_eps = r
            .kv_f64_first(&["qwen4exp.hc_eps", "hc_eps"])
            .unwrap_or(rms_eps as f64) as f32;

        let mut ple_layers: Vec<usize> = r
            .kv_int_list(&[
                "qwen4exp.ple_layers",
                "ple_layers",
                "text_config.ple_layers",
            ])
            .into_iter()
            .filter_map(|v| usize::try_from(v).ok())
            .collect();
        if ple_layers.is_empty() {
            if let Some(pi) = r.ple_table_info() {
                ple_layers.push(pi.layer);
            }
        }
        let ple_info = r.ple_table_info();
        let ple_ngram_size = ple_info
            .as_ref()
            .map(|p| p.ngram_size)
            .unwrap_or_else(|| {
                r.kv_int_first(&["qwen4exp.ple_ngram", "ple_ngram", "text_config.ple_ngram_size"])
                    .unwrap_or(0) as usize
            });
        let ple_dim = ple_info
            .as_ref()
            .map(|p| p.ple_dim)
            .unwrap_or_else(|| {
                r.kv_int_first(&["qwen4exp.ple_embed_dim", "ple_embed_dim", "text_config.ple_dim"])
                    .unwrap_or(0) as usize
            });
        let ple_conv_kernel = ple_info
            .as_ref()
            .map(|p| p.conv_kernel)
            .unwrap_or_else(|| {
                r.kv_int_first(&["qwen4exp.ple_conv_width", "ple_conv_width", "text_config.ple_conv_kernel"])
                    .unwrap_or(0) as usize
            });

        let ssm_d_conv = r
            .kv_int_first(&[
                "ssm.conv_kernel",
                "qwen4exp.ssm.conv_kernel",
                "linear_conv_kernel_dim",
                "text_config.linear_conv_kernel_dim",
            ])
            .unwrap_or(0) as usize;
        let ssm_state_size = r
            .kv_int_first(&[
                "ssm.state_size",
                "qwen4exp.ssm.state_size",
                "linear_key_head_dim",
                "text_config.linear_key_head_dim",
            ])
            .unwrap_or(0) as usize;
        let ssm_n_group = r
            .kv_int_first(&[
                "ssm.group_count",
                "qwen4exp.ssm.group_count",
                "linear_num_key_heads",
                "text_config.linear_num_key_heads",
            ])
            .unwrap_or(0) as usize;
        let ssm_dt_rank = r
            .kv_int_first(&[
                "ssm.time_step_rank",
                "qwen4exp.ssm.time_step_rank",
                "linear_num_value_heads",
                "text_config.linear_num_value_heads",
            ])
            .unwrap_or(0) as usize;
        let ssm_inner_size = r
            .kv_int_first(&["ssm.inner_size", "qwen4exp.ssm.inner_size"])
            .map(|v| v as usize)
            .unwrap_or(ssm_state_size * ssm_dt_rank);

        let indexer_n_head = r
            .kv_int_first(&[
                "qwen4exp.qsa_n_head",
                "index_n_heads",
                "text_config.index_n_heads",
                "indexer_n_head",
            ])
            .unwrap_or(0) as usize;
        let indexer_head_size = r
            .kv_int_first(&[
                "qwen4exp.qsa_head_dim",
                "index_head_dim",
                "text_config.index_head_dim",
                "indexer_head_size",
            ])
            .unwrap_or(0) as usize;
        let indexer_top_k = r
            .kv_int_first(&[
                "qwen4exp.qsa_topk",
                "index_topk",
                "text_config.index_topk",
                "indexer_top_k",
            ])
            .unwrap_or(0) as usize;
        let indexer_kpool = r
            .kv_int_first(&[
                "qwen4exp.qsa_ratio",
                "indexer_kpool",
                "text_config.indexer_compress_ratio",
            ])
            .unwrap_or(1)
            .max(1) as usize;

        let q_lora_rank = r
            .kv_int_first(&["q_lora_rank", "text_config.q_lora_rank"])
            .unwrap_or(0) as usize;
        let kv_lora_rank = r
            .kv_int_first(&["kv_lora_rank", "text_config.kv_lora_rank"])
            .unwrap_or(0) as usize;
        let qk_nope_head_dim = r
            .kv_int_first(&["qk_nope_head_dim", "text_config.qk_nope_head_dim"])
            .unwrap_or(0) as usize;
        let qk_rope_head_dim = r
            .kv_int_first(&["qk_rope_head_dim", "text_config.qk_rope_head_dim"])
            .unwrap_or(0) as usize;
        let v_head_dim = r
            .kv_int_first(&["v_head_dim", "text_config.v_head_dim"])
            .unwrap_or(0) as usize;

        let mut eos_token_ids: Vec<i32> = Vec::new();
        if let Some(ref v) = r.vocab {
            if v.eos >= 0 {
                eos_token_ids.push(v.eos);
            }
            if v.eot >= 0 && !eos_token_ids.contains(&v.eot) {
                eos_token_ids.push(v.eot);
            }
        }
        for id in r.kv_int_list(&[
            "generation.eos_token_id",
            "eos_token_id",
            "text_config.eos_token_id",
        ]) {
            let i = id as i32;
            if i >= 0 && !eos_token_ids.contains(&i) {
                eos_token_ids.push(i);
            }
        }
        if eos_token_ids.is_empty() {
            eos_token_ids.push(if matches!(arch, ArchKind::Qwen4 | ArchKind::Qwen4Moe) {
                248046
            } else if matches!(arch, ArchKind::Qwen3 | ArchKind::Qwen3Moe | ArchKind::Qwen2) {
                151645
            } else if arch == ArchKind::MuseGlimmer {
                200008
            } else {
                2
            });
        }
        let pad_token_id = r
            .vocab
            .as_ref()
            .and_then(|v| if v.pad_id >= 0 { Some(v.pad_id) } else { None })
            .or_else(|| {
                r.kv_int_first(&["pad_token_id", "text_config.pad_token_id", "generation.pad_token_id"])
                    .map(|v| v as i32)
            })
            .unwrap_or(0);

        let n_nextn_layers = r
            .kv_int_first(&["num_nextn_predict_layers", "text_config.num_nextn_predict_layers"])
            .unwrap_or(0) as usize;

        Ok(Self {
            arch,
            arch_name,
            n_layer,
            n_embd,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            vocab_size,
            rope_dim,
            rope_dim_full,
            rope_full_head_split,
            rope_theta,
            rope_theta_local,
            rope_neox: true,
            conv_l_cache: 0,
            rms_eps,
            post_norm_eps,
            norm_weight_offset,
            embd_scale,
            embed_rms_norm,
            logit_scale,
            qk_scale_factor,
            act_kind,
            has_qk_norm,
            has_post_attn_norm,
            has_post_ffn_norm,
            tie_word_embeddings,
            swa_window,
            layer_is_swa,
            layer_no_rope,
            attn_logit_softcap,
            final_logit_softcap,
            n_expert,
            n_expert_used,
            n_ff_exp,
            n_shared_expert,
            n_ff_shared,
            moe_norm_topk,
            moe_sigmoid_router,
            moe_router_mode: 0,
            moe_router_scale,
            first_k_dense_replace,
            moe_layer_step,
            layer_is_moe,
            n_ff_dense: n_ff,
            has_shared_expert_gate,
            q_lora_rank,
            kv_lora_rank,
            o_groups: 0,
            o_lora_rank: 0,
            compress_ratios: Vec::new(),
            compress_rope_theta: 0.0,
            kv_source_layers: Vec::new(),
            yarn_factor: 1.0,
            yarn_orig_ctx: 0,
            engram_pad_token_id: 0,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            hc_mult,
            hc_low_rank,
            hc_sinkhorn_iters,
            hc_eps,
            ple_layers,
            ple_ngram_size,
            ple_dim,
            ple_conv_kernel,
            kda_head_dim: ssm_state_size,
            ssm_d_conv,
            ssm_state_size,
            ssm_n_group,
            ssm_dt_rank,
            ssm_inner_size,
            hadamard_block_size: 0,
            gdn_v_grouped: false,
            layer_is_linear,
            indexer_n_head,
            indexer_head_size,
            indexer_top_k,
            indexer_kpool,
            swiglu_clamp: 0.0,
            swiglu_alpha: 1.0,
            eos_token_ids,
            pad_token_id,
            n_nextn_layers,
            layer_prefix: String::new(),
            weight_prefix: String::new(),
        })
    }
}