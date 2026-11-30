use anyhow::{anyhow, Result};
use crate::weights::WeightSource;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchKind {
    Inkling2,
    Qwen3,
    Qwen2,
    Llama,
    Mistral,
    Gemma,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActKind {
    SwiGlu = 0,
    GeGlu = 1,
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
    pub rope_theta: f32,
    pub rope_neox: bool,
    pub rms_eps: f32,
    pub norm_weight_offset: f32,
    pub embd_scale: f32,
    pub act_kind: ActKind,
    pub has_qk_norm: bool,
    pub tie_word_embeddings: bool,
    pub swa_window: usize,
    pub attn_logit_softcap: f32,
    pub final_logit_softcap: f32,
    pub eos_token_ids: Vec<i32>,
    pub pad_token_id: i32,
    pub layer_prefix: String,
    pub weight_prefix: String,
}

impl LlmConfig {
    pub fn detect(src: &WeightSource) -> Result<Self> {
        match src {
            WeightSource::Gguf(g, _) => Self::from_gguf(g),
            WeightSource::Safetensors { st, config, .. } => Self::from_hf(st, config),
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

    fn from_gguf(g: &rad_gguf::GgufFile) -> Result<Self> {
        let arch_str = g.kv_str("general.architecture").unwrap_or("llama").to_string();
        let arch = match arch_str.as_str() {
            "inkling2_loop" | "inkling2" => ArchKind::Inkling2,
            "qwen3" | "qwen3vl" | "qwen3_vl" | "qwen35" => ArchKind::Qwen3,
            "qwen2" | "qwen2vl" => ArchKind::Qwen2,
            "gemma" | "gemma2" | "gemma3" | "gemma4" => ArchKind::Gemma,
            "mistral" | "mistral3" => ArchKind::Mistral,
            _ => ArchKind::Llama,
        };
        let p = arch_str.as_str();
        let n_layer = g.kv_u64(&format!("{p}.block_count")).unwrap_or(32) as usize;
        let n_embd = g.kv_u64(&format!("{p}.embedding_length")).unwrap_or(2048) as usize;
        let n_ff = g.kv_u64(&format!("{p}.feed_forward_length")).unwrap_or(n_embd as u64 * 3) as usize;
        let n_head = g.kv_u64(&format!("{p}.attention.head_count")).unwrap_or(16) as usize;
        let n_head_kv = g.kv_u64(&format!("{p}.attention.head_count_kv")).unwrap_or(n_head as u64) as usize;
        let head_dim = g
            .kv_u64(&format!("{p}.attention.key_length"))
            .map(|v| v as usize)
            .unwrap_or(n_embd / n_head.max(1));
        let rope_dim = g
            .kv_u64(&format!("{p}.rope.dimension_count"))
            .map(|v| v as usize)
            .unwrap_or(head_dim);
        let rope_theta = g.kv_f32(&format!("{p}.rope.freq_base")).unwrap_or(1000000.0);
        let rms_eps = g.kv_f32(&format!("{p}.attention.layer_norm_rms_epsilon")).unwrap_or(1e-6);
        let vocab_size = g
            .tensors
            .get("token_embd.weight")
            .map(|t| t.dims[1] as usize)
            .unwrap_or(151936);
        let has_qk_norm = g.has_tensor("blk.0.attn_q_norm.weight");
        let tie_word_embeddings = !g.has_tensor("output.weight");
        let rope_neox = !matches!(arch, ArchKind::Llama | ArchKind::Mistral);
        let norm_weight_offset = if arch == ArchKind::Gemma { 1.0 } else { 0.0 };
        let embd_scale = if arch == ArchKind::Gemma { (n_embd as f32).sqrt() } else { 1.0 };
        let act_kind = if arch == ArchKind::Gemma { ActKind::GeGlu } else { ActKind::SwiGlu };
        let swa_window = g.kv_u64(&format!("{p}.attention.sliding_window")).unwrap_or(0) as usize;
        let attn_logit_softcap = g.kv_f32(&format!("{p}.attn_logit_softcapping")).unwrap_or(0.0);
        let final_logit_softcap = g.kv_f32(&format!("{p}.final_logit_softcapping")).unwrap_or(0.0);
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
            eos.push(if matches!(arch, ArchKind::Qwen3 | ArchKind::Qwen2) { 151645 } else { 2 });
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
            rope_theta,
            rope_neox,
            rms_eps,
            norm_weight_offset,
            embd_scale,
            act_kind,
            has_qk_norm,
            tie_word_embeddings,
            swa_window,
            attn_logit_softcap,
            final_logit_softcap,
            eos_token_ids: eos,
            pad_token_id,
            layer_prefix: "blk.".to_string(),
            weight_prefix: String::new(),
        })
    }

    fn from_hf(st: &crate::safetensors::ShardedSafetensors, root_cfg: &serde_json::Value) -> Result<Self> {
        let tc = root_cfg.get("text_config").unwrap_or(root_cfg);
        let mt = tc
            .get("model_type")
            .or_else(|| root_cfg.get("model_type"))
            .and_then(|v| v.as_str())
            .unwrap_or("qwen3");
        let arch = match mt {
            "inkling2_loop" | "inkling2" => ArchKind::Inkling2,
            "qwen3" | "qwen3_vl" | "qwen3_vl_text" | "qwen3_5" | "qwen3_5_text" => ArchKind::Qwen3,
            "qwen2" | "qwen2_vl" => ArchKind::Qwen2,
            "gemma" | "gemma2" | "gemma3" | "gemma3_text" | "gemma4" | "gemma4_text" => ArchKind::Gemma,
            "mistral" | "mistral3" => ArchKind::Mistral,
            _ => ArchKind::Llama,
        };
        let n_layer = tc["num_hidden_layers"]
            .as_u64()
            .ok_or_else(|| anyhow!("missing num_hidden_layers in config.json"))? as usize;
        let n_embd = tc["hidden_size"]
            .as_u64()
            .ok_or_else(|| anyhow!("missing hidden_size in config.json"))? as usize;
        let n_ff = tc["intermediate_size"].as_u64().unwrap_or(n_embd as u64 * 3) as usize;
        let n_head = tc["num_attention_heads"].as_u64().unwrap_or(16) as usize;
        let n_head_kv = tc["num_key_value_heads"].as_u64().unwrap_or(n_head as u64) as usize;
        let head_dim = tc["head_dim"].as_u64().map(|v| v as usize).unwrap_or(n_embd / n_head.max(1));
        let partial = tc["partial_rotary_factor"].as_f64().unwrap_or(1.0);
        let rope_dim = ((head_dim as f64) * partial).round() as usize;
        let rope_theta = tc
            .get("rope_theta")
            .and_then(|v| v.as_f64())
            .or_else(|| tc.get("rope_parameters").and_then(|r| r.get("rope_theta")).and_then(|v| v.as_f64()))
            .unwrap_or(1000000.0) as f32;
        let rms_eps = tc["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32;
        let vocab_size = tc["vocab_size"].as_u64().unwrap_or(151936) as usize;
        let weight_prefix = if st.has_tensor("model.language_model.embed_tokens.weight") {
            "model.language_model.".to_string()
        } else if st.has_tensor("language_model.model.embed_tokens.weight") {
            "language_model.model.".to_string()
        } else if st.has_tensor("model.embed_tokens.weight") {
            "model.".to_string()
        } else {
            String::new()
        };
        let layer_prefix = format!("{weight_prefix}layers.");
        let has_qk_norm = st.has_tensor(&format!("{layer_prefix}0.self_attn.q_norm.weight"));
        let tie_word_embeddings = tc
            .get("tie_word_embeddings")
            .or_else(|| root_cfg.get("tie_word_embeddings"))
            .and_then(|v| v.as_bool())
            .unwrap_or_else(|| !st.has_tensor("lm_head.weight") && !st.has_tensor("language_model.lm_head.weight"));
        let norm_weight_offset = if arch == ArchKind::Gemma { 1.0 } else { 0.0 };
        let embd_scale = if arch == ArchKind::Gemma { (n_embd as f32).sqrt() } else { 1.0 };
        let act_kind = match tc.get("hidden_act").and_then(|v| v.as_str()).unwrap_or("silu") {
            "gelu" | "gelu_pytorch_tanh" | "gelu_new" => ActKind::GeGlu,
            _ => ActKind::SwiGlu,
        };
        let swa_window = tc.get("sliding_window").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let attn_logit_softcap = tc.get("attn_logit_softcapping").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
        let final_logit_softcap = tc.get("final_logit_softcapping").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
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
            eos.push(if matches!(arch, ArchKind::Qwen3 | ArchKind::Qwen2) { 151645 } else { 2 });
        }
        let pad_token_id = tc
            .get("pad_token_id")
            .or_else(|| root_cfg.get("pad_token_id"))
            .and_then(|v| v.as_i64())
            .unwrap_or(151643) as i32;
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
            rope_theta,
            rope_neox: true,
            rms_eps,
            norm_weight_offset,
            embd_scale,
            act_kind,
            has_qk_norm,
            tie_word_embeddings,
            swa_window,
            attn_logit_softcap,
            final_logit_softcap,
            eos_token_ids: eos,
            pad_token_id,
            layer_prefix,
            weight_prefix,
        })
    }
}
