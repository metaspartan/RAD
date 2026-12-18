use anyhow::Result;
use rad_core::weights::WeightSource;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FluxArch {
    Flux3,
    Flux2,
    ZImage,
    QwenImage21,
    Krea2,
    MiniMaxH3Image,
    MossImage,
    SenseNovaMot,
    Ideogram46,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PromptTemplate {
    Qwen3,
    Qwen3NoThink,
    Mistral,
    QwenImage21,
    Krea2,
    Ideogram46,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Flux3Config {
    pub arch: FluxArch,
    pub prompt_template: PromptTemplate,
    pub in_channels: usize,
    pub cond_in_channels: usize,
    pub num_layers: usize,
    pub num_single_layers: usize,
    pub num_refiner_layers: usize,
    pub num_attention_heads: usize,
    pub attention_head_dim: usize,
    pub joint_attention_dim: usize,
    pub timestep_channels: usize,
    pub adaln_dim: usize,
    pub mlp_ratio: f32,
    pub axes_dims_rope: [usize; 4],
    pub rope_theta: f32,
    pub eps: f32,
    pub flow_map: bool,
    pub has_guidance_embed: bool,
    pub unpadded_text: bool,
    pub shift: f32,
    pub default_steps: usize,
    pub default_guidance: f32,
    pub image_rope_scale: f32,
    pub pad_multiple: usize,
    pub text_out_layers: Vec<usize>,
    pub sample_sigmas: Option<Vec<f32>>,
}

impl Default for Flux3Config {
    fn default() -> Self {
        Self {
            arch: FluxArch::Flux3,
            prompt_template: PromptTemplate::Qwen3,
            in_channels: 128,
            cond_in_channels: 128,
            num_layers: 5,
            num_single_layers: 28,
            num_refiner_layers: 0,
            num_attention_heads: 24,
            attention_head_dim: 128,
            joint_attention_dim: 20480,
            timestep_channels: 256,
            adaln_dim: 0,
            mlp_ratio: 3.0,
            axes_dims_rope: [32, 32, 32, 32],
            rope_theta: 10000.0,
            eps: 1e-6,
            flow_map: true,
            has_guidance_embed: false,
            unpadded_text: false,
            shift: 6.93,
            default_steps: 16,
            default_guidance: 1.0,
            image_rope_scale: 0.5,
            pad_multiple: 80,
            text_out_layers: vec![4, 8, 12, 16, 20, 24, 28, 32],
            sample_sigmas: None,
        }
    }
}

impl Flux3Config {
    pub fn inner_dim(&self) -> usize {
        self.num_attention_heads * self.attention_head_dim
    }

    pub fn mlp_inner_dim(&self) -> usize {
        (self.inner_dim() as f32 * self.mlp_ratio).round() as usize
    }

    pub fn from_source(src: &WeightSource) -> Result<Self> {
        let mut cfg = Self::default();
        let is_ideogram46 = match src {
            WeightSource::Safetensors { config, .. } if config.is_object() => {
                config["_class_name"].as_str().map(|s| s.contains("Ideogram46")).unwrap_or(false)
                    || config["llm_features_dim"].as_u64().is_some()
            }
            _ => false,
        } || src.has_tensor("ref_x_embedder.weight")
            || src.has_tensor("llm_embedder.weight")
            || src.has_tensor("context_embedder.linear.weight") && src.has_tensor("ref_embedder.weight");
        if is_ideogram46 {
            cfg.arch = FluxArch::Ideogram46;
            cfg.prompt_template = PromptTemplate::Ideogram46;
            cfg.unpadded_text = true;
            cfg.flow_map = false;
            cfg.has_guidance_embed = false;
            cfg.in_channels = 128;
            cfg.cond_in_channels = 512;
            cfg.num_layers = 34;
            cfg.num_single_layers = 0;
            cfg.num_attention_heads = 18;
            cfg.attention_head_dim = 256;
            cfg.joint_attention_dim = 53248;
            cfg.timestep_channels = 256;
            cfg.adaln_dim = 512;
            cfg.mlp_ratio = 12288.0 / 4608.0;
            cfg.axes_dims_rope = [64, 64, 64, 64];
            cfg.rope_theta = 10000.0;
            cfg.eps = 1e-6;
            cfg.shift = 1.0;
            cfg.default_steps = 12;
            cfg.default_guidance = 1.0;
            cfg.image_rope_scale = 1.0;
            cfg.pad_multiple = 1;
            cfg.text_out_layers = vec![2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 34, 36];
            if let WeightSource::Safetensors { config, .. } = src {
                if config.is_object() {
                    if let Some(v) = config["num_layers"].as_u64() { cfg.num_layers = v as usize; }
                    if let Some(v) = config["num_attention_heads"].as_u64() { cfg.num_attention_heads = v as usize; }
                    if let Some(v) = config["attention_head_dim"].as_u64() { cfg.attention_head_dim = v as usize; }
                    if let Some(v) = config["in_channels"].as_u64() { cfg.in_channels = v as usize; }
                    if let Some(v) = config["ref_in_channels"].as_u64() { cfg.cond_in_channels = v as usize; }
                    if let Some(v) = config["llm_features_dim"].as_u64() { cfg.joint_attention_dim = v as usize; }
                    if let Some(v) = config["adaln_dim"].as_u64() { cfg.adaln_dim = v as usize; }
                    if let Some(v) = config["intermediate_size"].as_u64() {
                        let hd = (cfg.num_attention_heads * cfg.attention_head_dim).max(1);
                        cfg.mlp_ratio = (v as f32) / (hd as f32);
                    }
                    if let Some(v) = config["rope_theta"].as_f64() { cfg.rope_theta = v as f32; }
                    if let Some(v) = config["eps"].as_f64() { cfg.eps = v as f32; }
                }
            }
            return Ok(cfg);
        }
        let is_sensenova = src.has_tensor("language_model.model.layers.0.self_attn.q_proj_mot_gen.weight")
            || src.has_tensor("model.layers.0.self_attn.q_proj_mot_gen.weight")
            || src.has_tensor("fm_modules.fm_head.conv1.weight");
        if is_sensenova {
            cfg.arch = FluxArch::SenseNovaMot;
            cfg.prompt_template = PromptTemplate::Qwen3;
            cfg.unpadded_text = true;
            cfg.flow_map = false;
            cfg.has_guidance_embed = false;
            cfg.in_channels = 3;
            cfg.cond_in_channels = 3;
            cfg.num_attention_heads = 32;
            cfg.attention_head_dim = 128;
            cfg.joint_attention_dim = 4096;
            cfg.timestep_channels = 256;
            cfg.mlp_ratio = 3.0;
            cfg.axes_dims_rope = [32, 48, 48, 0];
            cfg.rope_theta = 1000000.0;
            cfg.eps = 1e-6;
            cfg.shift = 3.0;
            cfg.default_steps = 50;
            cfg.default_guidance = 4.0;
            cfg.image_rope_scale = 1.0;
            cfg.pad_multiple = 1;
            cfg.text_out_layers = vec![35];
            cfg.num_single_layers = 0;
            let lpfx = if src.has_tensor("language_model.model.layers.0.self_attn.q_proj_mot_gen.weight") {
                "language_model.model."
            } else {
                "model."
            };
            let mut nl = 0usize;
            while src.has_tensor(&format!("{lpfx}layers.{nl}.self_attn.q_proj_mot_gen.weight")) {
                nl += 1;
            }
            cfg.num_layers = nl.max(1);
            if let Ok(sh) = src.tensor_shape(&format!("{lpfx}layers.0.self_attn.q_proj_mot_gen.weight")) {
                if sh.len() >= 2 {
                    cfg.num_attention_heads = (sh[0] / 128).max(1);
                    cfg.joint_attention_dim = sh[1];
                }
            }
            if let Ok(sh) = src.tensor_shape(&format!("{lpfx}layers.0.mlp.gate_proj_mot_gen.weight")) {
                if sh.len() >= 2 && sh[1] > 0 {
                    cfg.mlp_ratio = (sh[0] as f32) / (sh[1] as f32);
                }
            }
            return Ok(cfg);
        }
        let is_krea2 = src.has_tensor("txtfusion.layerwise.0.attn.wq.weight")
            || src.has_tensor("text_fusion.layerwise.0.attn.to_q.weight")
            || src.has_tensor("model.diffusion_model.txtfusion.layerwise.0.attn.wq.weight")
            || src.has_tensor("model.diffusion_model.text_fusion.layerwise.0.attn.to_q.weight")
            || src.has_tensor("diffusion_model.txtfusion.layerwise.0.attn.wq.weight")
            || src.has_tensor("blocks.0.mod.table");
        if is_krea2 {
            cfg.arch = FluxArch::Krea2;
            cfg.prompt_template = PromptTemplate::Krea2;
            cfg.unpadded_text = true;
            cfg.flow_map = false;
            cfg.has_guidance_embed = false;
            cfg.in_channels = 16;
            cfg.cond_in_channels = 16;
            cfg.num_attention_heads = 48;
            cfg.attention_head_dim = 128;
            cfg.joint_attention_dim = 2560;
            cfg.timestep_channels = 256;
            cfg.mlp_ratio = 8.0 / 3.0;
            cfg.axes_dims_rope = [32, 48, 48, 0];
            cfg.rope_theta = 10000.0;
            cfg.eps = 1e-6;
            cfg.shift = 3.158;
            cfg.default_steps = 8;
            cfg.default_guidance = 1.0;
            cfg.image_rope_scale = 1.0;
            cfg.pad_multiple = 1;
            cfg.text_out_layers = vec![1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34];
            cfg.num_single_layers = 0;
            let pfx = if src.has_tensor("model.diffusion_model.txtfusion.layerwise.0.attn.wq.weight")
                || src.has_tensor("model.diffusion_model.text_fusion.layerwise.0.attn.to_q.weight")
            {
                "model.diffusion_model."
            } else if src.has_tensor("diffusion_model.txtfusion.layerwise.0.attn.wq.weight")
                || src.has_tensor("diffusion_model.text_fusion.layerwise.0.attn.to_q.weight")
            {
                "diffusion_model."
            } else {
                ""
            };
            if let Ok(sh) = src.tensor_shape(&format!("{pfx}img_in.weight"))
                .or_else(|_| src.tensor_shape(&format!("{pfx}x_embedder.weight")))
            {
                if sh.len() >= 2 {
                    cfg.num_attention_heads = (sh[0] / 128).max(1);
                    cfg.in_channels = sh[1];
                    cfg.cond_in_channels = sh[1];
                }
            }
            if let Ok(sh) = src.tensor_shape(&format!("{pfx}txtfusion.layerwise.0.attn.wq.weight"))
                .or_else(|_| src.tensor_shape(&format!("{pfx}text_fusion.layerwise.0.attn.to_q.weight")))
            {
                if sh.len() >= 2 {
                    cfg.joint_attention_dim = sh[1];
                }
            }
            let mut nl = 0usize;
            while src.has_tensor(&format!("{pfx}blocks.{nl}.attn.wq.weight"))
                || src.has_tensor(&format!("{pfx}transformer_blocks.{nl}.attn.to_q.weight"))
            {
                nl += 1;
            }
            cfg.num_layers = nl.max(1);
            if let Ok(sh) = src.tensor_shape(&format!("{pfx}blocks.0.mlp.gate.weight"))
                .or_else(|_| src.tensor_shape(&format!("{pfx}transformer_blocks.0.ff.gate.weight")))
            {
                if sh.len() >= 2 && sh[1] > 0 {
                    cfg.mlp_ratio = (sh[0] as f32) / (sh[1] as f32);
                }
            }
            let p_low = src.base_dir().to_string_lossy().to_ascii_lowercase();
            if !p_low.contains("turbo") {
                cfg.default_steps = 28;
                cfg.default_guidance = 3.5;
            }
            return Ok(cfg);
        }
        let is_minimax_h3 = src.has_tensor("adaln_t_table")
            || src.has_tensor("model.diffusion_model.adaln_t_table")
            || src.has_tensor("diffusion_model.adaln_t_table")
            || src.has_tensor("pdd_proj_out.0.weight")
            || (src.has_tensor("blocks.0.attn.qkv_proj.weight") && src.has_tensor("video_patch_proj.weight"))
            || (src.has_tensor("model.diffusion_model.blocks.0.attn.qkv_proj.weight") && src.has_tensor("model.diffusion_model.video_patch_proj.weight"));
        if is_minimax_h3 {
            cfg.arch = FluxArch::MiniMaxH3Image;
            cfg.prompt_template = PromptTemplate::Qwen3;
            cfg.unpadded_text = true;
            cfg.flow_map = false;
            cfg.has_guidance_embed = false;
            cfg.in_channels = 64;
            cfg.cond_in_channels = 64;
            cfg.num_attention_heads = 56;
            cfg.attention_head_dim = 128;
            cfg.joint_attention_dim = 2560;
            cfg.timestep_channels = 256;
            cfg.mlp_ratio = 2.6666667;
            cfg.axes_dims_rope = [16, 56, 56, 0];
            cfg.rope_theta = 10000.0;
            cfg.eps = 1e-6;
            cfg.shift = 1.0;
            cfg.default_steps = 6;
            cfg.default_guidance = 1.0;
            cfg.image_rope_scale = 1.0;
            cfg.pad_multiple = 1;
            cfg.text_out_layers = vec![35];
            cfg.num_single_layers = 0;
            cfg.sample_sigmas = Some(vec![1.0, 0.9467, 0.8693, 0.7478, 0.5313, 0.25, 0.0]);
            let pfx = if src.has_tensor("model.diffusion_model.blocks.0.attn.qkv_proj.weight")
                || src.has_tensor("model.diffusion_model.adaln_t_table")
            {
                "model.diffusion_model."
            } else if src.has_tensor("diffusion_model.blocks.0.attn.qkv_proj.weight")
                || src.has_tensor("diffusion_model.adaln_t_table")
            {
                "diffusion_model."
            } else {
                ""
            };
            if let Ok(sh) = src.tensor_shape(&format!("{pfx}video_patch_proj.weight"))
                .or_else(|_| src.tensor_shape(&format!("{pfx}proj_in.weight")))
            {
                if sh.len() >= 2 {
                    cfg.in_channels = sh[1];
                    cfg.cond_in_channels = sh[1];
                }
            }
            if let Ok(sh) = src.tensor_shape(&format!("{pfx}condition_proj.weight"))
                .or_else(|_| src.tensor_shape(&format!("{pfx}context_embedder.weight")))
            {
                if sh.len() >= 2 {
                    cfg.joint_attention_dim = sh[1];
                }
            }
            if let Ok(sh) = src.tensor_shape(&format!("{pfx}blocks.0.attn.out_proj.weight"))
                .or_else(|_| src.tensor_shape(&format!("{pfx}transformer_blocks.0.attn.to_out.0.weight")))
            {
                if sh.len() >= 2 {
                    cfg.num_attention_heads = (sh[1] / 128).max(1);
                }
            }
            let mut nl = 0usize;
            while src.has_tensor(&format!("{pfx}blocks.{nl}.attn.qkv_proj.weight"))
                || src.has_tensor(&format!("{pfx}transformer_blocks.{nl}.attn.to_q.weight"))
                || src.has_tensor(&format!("{pfx}transformer_blocks.{nl}.attn.qkv_proj.weight"))
            {
                nl += 1;
            }
            cfg.num_layers = nl.max(1);
            return Ok(cfg);
        }
        let is_moss = (src.has_tensor("video_embedder.weight") && src.has_tensor("shared_block_modulation.weight"))
            || (src.has_tensor("model.diffusion_model.video_embedder.weight") && src.has_tensor("model.diffusion_model.shared_block_modulation.weight"))
            || (src.has_tensor("diffusion_model.video_embedder.weight") && src.has_tensor("diffusion_model.shared_block_modulation.weight"));
        if is_moss {
            cfg.arch = FluxArch::MossImage;
            cfg.prompt_template = PromptTemplate::Qwen3;
            cfg.unpadded_text = true;
            cfg.flow_map = false;
            cfg.has_guidance_embed = false;
            cfg.in_channels = 128;
            cfg.cond_in_channels = 128;
            cfg.num_attention_heads = 24;
            cfg.attention_head_dim = 128;
            cfg.joint_attention_dim = 3584;
            cfg.timestep_channels = 256;
            cfg.mlp_ratio = 3.0;
            cfg.axes_dims_rope = [16, 56, 56, 0];
            cfg.rope_theta = 10000.0;
            cfg.eps = 1e-6;
            cfg.shift = 5.0;
            cfg.default_steps = 50;
            cfg.default_guidance = 5.0;
            cfg.image_rope_scale = 1.0;
            cfg.pad_multiple = 1;
            cfg.text_out_layers = vec![35];
            cfg.num_single_layers = 0;
            let pfx = if src.has_tensor("model.diffusion_model.video_embedder.weight") {
                "model.diffusion_model."
            } else if src.has_tensor("diffusion_model.video_embedder.weight") {
                "diffusion_model."
            } else {
                ""
            };
            if let Ok(sh) = src.tensor_shape(&format!("{pfx}video_embedder.weight")) {
                if sh.len() >= 2 {
                    cfg.num_attention_heads = (sh[0] / 128).max(1);
                    cfg.in_channels = sh[1];
                    cfg.cond_in_channels = sh[1];
                }
            }
            if let Ok(sh) = src.tensor_shape(&format!("{pfx}text_embedder.proj.weight")) {
                if sh.len() >= 2 {
                    cfg.joint_attention_dim = sh[1];
                }
            }
            if let Ok(sh) = src.tensor_shape(&format!("{pfx}layers.0.ffn_video.up_gate_proj.weight")) {
                if sh.len() >= 2 && sh[1] > 0 {
                    cfg.mlp_ratio = (sh[0] as f32) / (2.0 * sh[1] as f32);
                }
            }
            let mut nl = 0usize;
            while src.has_tensor(&format!("{pfx}layers.{nl}.attn.q_video.weight")) {
                nl += 1;
            }
            cfg.num_layers = nl.max(1);
            return Ok(cfg);
        }
        let is_zimage = src.has_tensor("noise_refiner.0.attention.to_q.weight")
            || src.has_tensor("noise_refiner.0.attention.qkv.weight")
            || src.has_tensor("cap_embedder.0.weight");
        if is_zimage {
            cfg.arch = FluxArch::ZImage;
            cfg.prompt_template = PromptTemplate::Qwen3;
            cfg.unpadded_text = true;
            cfg.flow_map = false;
            cfg.has_guidance_embed = false;
            cfg.in_channels = 64;
            cfg.cond_in_channels = 64;
            cfg.num_attention_heads = 30;
            cfg.attention_head_dim = 128;
            cfg.joint_attention_dim = 2560;
            cfg.timestep_channels = 256;
            cfg.adaln_dim = 256;
            cfg.mlp_ratio = 8.0 / 3.0;
            cfg.axes_dims_rope = [32, 48, 48, 0];
            cfg.rope_theta = 256.0;
            cfg.eps = 1e-5;
            cfg.shift = 3.0;
            cfg.default_steps = 8;
            cfg.default_guidance = 0.0;
            cfg.image_rope_scale = 1.0;
            cfg.pad_multiple = 32;
            cfg.text_out_layers = vec![35];
            cfg.num_single_layers = 0;
            if let Ok(sh) = src
                .tensor_shape("all_x_embedder.2-1.weight")
                .or_else(|_| src.tensor_shape("x_embedder.weight"))
            {
                if sh.len() >= 2 {
                    cfg.num_attention_heads = (sh[0] / 128).max(1);
                    cfg.in_channels = sh[1];
                    cfg.cond_in_channels = sh[1];
                }
            }
            if let Ok(sh) = src.tensor_shape("cap_embedder.1.weight") {
                if sh.len() >= 2 {
                    cfg.joint_attention_dim = sh[1];
                }
            }
            if let Ok(sh) = src.tensor_shape("layers.0.feed_forward.w1.weight") {
                if sh.len() >= 2 && sh[1] > 0 {
                    cfg.mlp_ratio = (sh[0] as f32) / (sh[1] as f32);
                }
            }
            let mut nl = 0usize;
            while src.has_tensor(&format!("layers.{nl}.attention.to_q.weight"))
                || src.has_tensor(&format!("layers.{nl}.attention.qkv.weight"))
            {
                nl += 1;
            }
            cfg.num_layers = nl.max(1);
            let mut nr = 0usize;
            while src.has_tensor(&format!("noise_refiner.{nr}.attention.to_q.weight"))
                || src.has_tensor(&format!("noise_refiner.{nr}.attention.qkv.weight"))
            {
                nr += 1;
            }
            cfg.num_refiner_layers = nr;
            if let WeightSource::Safetensors { config, .. } = src {
                if config.is_object() {
                    if let Some(v) = config["n_layers"].as_u64() { cfg.num_layers = v as usize; }
                    if let Some(v) = config["n_refiner_layers"].as_u64() { cfg.num_refiner_layers = v as usize; }
                    if let Some(v) = config["n_heads"].as_u64() { cfg.num_attention_heads = v as usize; }
                    if let Some(v) = config["cap_feat_dim"].as_u64() { cfg.joint_attention_dim = v as usize; }
                    if let Some(v) = config["rope_theta"].as_f64() { cfg.rope_theta = v as f32; }
                    if let Some(v) = config["norm_eps"].as_f64() { cfg.eps = v as f32; }
                    if let Some(arr) = config["axes_dims"].as_array() {
                        if arr.len() == 3 {
                            cfg.axes_dims_rope = [
                                arr[0].as_u64().unwrap_or(32) as usize,
                                arr[1].as_u64().unwrap_or(48) as usize,
                                arr[2].as_u64().unwrap_or(48) as usize,
                                0,
                            ];
                        }
                    }
                }
            }
            return Ok(cfg);
        }
        let is_qwen21 = src.has_tensor("txt_in.text_norm.weight")
            || src.has_tensor("model.diffusion_model.txt_in.text_norm.weight");
        if is_qwen21 {
            cfg.arch = FluxArch::QwenImage21;
            cfg.prompt_template = PromptTemplate::QwenImage21;
            cfg.unpadded_text = true;
            cfg.flow_map = false;
            cfg.has_guidance_embed = false;
            cfg.in_channels = 64;
            cfg.cond_in_channels = 64;
            cfg.num_attention_heads = 32;
            cfg.attention_head_dim = 128;
            cfg.joint_attention_dim = 4096;
            cfg.timestep_channels = 256;
            cfg.mlp_ratio = 3.0;
            cfg.axes_dims_rope = [16, 56, 56, 0];
            cfg.rope_theta = 10000.0;
            cfg.eps = 1e-6;
            cfg.shift = 1.0;
            cfg.default_steps = 40;
            cfg.default_guidance = 1.0;
            cfg.image_rope_scale = 1.0;
            cfg.pad_multiple = 1;
            cfg.text_out_layers = vec![36];
            cfg.num_single_layers = 0;
            let pfx = if src.has_tensor("model.diffusion_model.txt_in.text_norm.weight") {
                "model.diffusion_model."
            } else {
                ""
            };
            if let Ok(sh) = src.tensor_shape(&format!("{pfx}img_in.weight")) {
                if sh.len() >= 2 {
                    cfg.num_attention_heads = (sh[0] / 128).max(1);
                    cfg.in_channels = sh[1];
                    cfg.cond_in_channels = sh[1];
                }
            }
            if let Ok(sh) = src.tensor_shape(&format!("{pfx}txt_in.in_layer.weight")) {
                if sh.len() >= 2 {
                    cfg.joint_attention_dim = sh[1];
                }
            }
            let mut nl = 0usize;
            while src.has_tensor(&format!("{pfx}transformer_blocks.{nl}.attn.to_q.weight")) {
                nl += 1;
            }
            cfg.num_layers = nl.max(1);
            if let WeightSource::Safetensors { config, .. } = src {
                if config.is_object() {
                    if let Some(v) = config["num_layers"].as_u64() { cfg.num_layers = v as usize; }
                    if let Some(v) = config["num_attention_heads"].as_u64() { cfg.num_attention_heads = v as usize; }
                    if let Some(v) = config["attention_head_dim"].as_u64() { cfg.attention_head_dim = v as usize; }
                    if let Some(v) = config["context_in_dim"].as_u64() { cfg.joint_attention_dim = v as usize; }
                    if let Some(v) = config["in_channels"].as_u64() { cfg.in_channels = v as usize; cfg.cond_in_channels = v as usize; }
                    if let Some(v) = config["mlp_ratio"].as_f64() { cfg.mlp_ratio = v as f32; }
                    if let Some(v) = config["eps"].as_f64() { cfg.eps = v as f32; }
                    if let Some(arr) = config["axes_dims_rope"].as_array() {
                        if arr.len() == 3 {
                            cfg.axes_dims_rope = [
                                arr[0].as_u64().unwrap_or(16) as usize,
                                arr[1].as_u64().unwrap_or(56) as usize,
                                arr[2].as_u64().unwrap_or(56) as usize,
                                0,
                            ];
                        }
                    }
                }
            }
            let base_dir = src.base_dir();
            let idx_candidates = [
                base_dir.join("model_index.json"),
                base_dir.parent().map(|p| p.join("model_index.json")).unwrap_or_default(),
            ];
            for cand in &idx_candidates {
                if let Ok(raw) = std::fs::read_to_string(cand) {
                    if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
                        if let Some(arr) = v["sample_sigmas"].as_array() {
                            let sigs: Vec<f32> = arr.iter().filter_map(|x| x.as_f64().map(|f| f as f32)).collect();
                            if !sigs.is_empty() {
                                cfg.default_steps = sigs.len();
                                cfg.sample_sigmas = Some(sigs);
                                break;
                            }
                        }
                    }
                }
            }
            if cfg.sample_sigmas.is_none() {
                let path_str = format!(
                    "{} {}",
                    base_dir.to_string_lossy(),
                    src.file_name_hint().unwrap_or("")
                )
                .to_ascii_lowercase();
                if path_str.contains("turbo") {
                    cfg.sample_sigmas = Some(vec![
                        1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568,
                    ]);
                    cfg.default_steps = 8;
                }
            }
            return Ok(cfg);
        }
        let is_flux2_bfl = src.has_tensor("double_blocks.0.img_attn.qkv.weight")
            || src.has_tensor("double_stream_modulation_img.lin.weight");
        let is_flux2_dif = src.has_tensor("transformer_blocks.0.attn.to_q.weight")
            && (src.has_tensor("double_stream_modulation_img.linear.weight")
                || src.has_tensor("single_stream_modulation.linear.weight"));
        if is_flux2_bfl || is_flux2_dif {
            cfg.arch = FluxArch::Flux2;
            cfg.flow_map = false;
            cfg.rope_theta = 2000.0;
            cfg.image_rope_scale = 1.0;
            cfg.pad_multiple = 512;
            cfg.has_guidance_embed = src.has_tensor("guidance_in.in_layer.weight")
                || src.has_tensor("time_guidance_embed.guidance_embedder.linear_1.weight");
            if let Ok(sh) = src
                .tensor_shape("img_in.weight")
                .or_else(|_| src.tensor_shape("x_embedder.weight"))
            {
                if sh.len() >= 2 {
                    cfg.num_attention_heads = (sh[0] / 128).max(1);
                    cfg.attention_head_dim = 128;
                    cfg.in_channels = sh[1];
                    cfg.cond_in_channels = sh[1];
                }
            }
            if let Ok(sh) = src
                .tensor_shape("txt_in.weight")
                .or_else(|_| src.tensor_shape("context_embedder.weight"))
            {
                if sh.len() >= 2 {
                    cfg.joint_attention_dim = sh[1];
                }
            }
            if let Ok(sh) = src
                .tensor_shape("double_blocks.0.img_mlp.0.weight")
                .or_else(|_| src.tensor_shape("transformer_blocks.0.ff.linear_in.weight"))
            {
                if sh.len() >= 2 && sh[1] > 0 {
                    cfg.mlp_ratio = (sh[0] as f32) / (2.0 * sh[1] as f32);
                }
            }
            let mut nl = 0usize;
            while src.has_tensor(&format!("double_blocks.{nl}.img_attn.qkv.weight"))
                || src.has_tensor(&format!("transformer_blocks.{nl}.attn.to_q.weight"))
            {
                nl += 1;
            }
            if nl > 0 {
                cfg.num_layers = nl;
            }
            let mut ns = 0usize;
            while src.has_tensor(&format!("single_blocks.{ns}.linear1.weight"))
                || src.has_tensor(&format!("single_transformer_blocks.{ns}.attn.to_qkv_mlp_proj.weight"))
            {
                ns += 1;
            }
            if ns > 0 {
                cfg.num_single_layers = ns;
            }
            if cfg.joint_attention_dim == 15360 {
                cfg.prompt_template = PromptTemplate::Mistral;
                cfg.text_out_layers = vec![10, 20, 30];
                cfg.default_steps = 28;
                cfg.default_guidance = 4.0;
            } else {
                cfg.prompt_template = PromptTemplate::Qwen3NoThink;
                cfg.text_out_layers = vec![9, 18, 27];
                let hint_low = src.base_dir().to_string_lossy().to_ascii_lowercase();
                if cfg.has_guidance_embed {
                    cfg.default_steps = 28;
                    cfg.default_guidance = 4.0;
                } else if hint_low.contains("base") {
                    cfg.default_steps = 50;
                    cfg.default_guidance = 4.0;
                } else {
                    cfg.default_steps = 4;
                    cfg.default_guidance = 1.0;
                }
            }
            if let WeightSource::Safetensors { config, .. } = src {
                if config.is_object() {
                    if let Some(v) = config["in_channels"].as_u64() { cfg.in_channels = v as usize; }
                    if let Some(v) = config["num_layers"].as_u64() { cfg.num_layers = v as usize; }
                    if let Some(v) = config["num_single_layers"].as_u64() { cfg.num_single_layers = v as usize; }
                    if let Some(v) = config["num_attention_heads"].as_u64() { cfg.num_attention_heads = v as usize; }
                    if let Some(v) = config["attention_head_dim"].as_u64() { cfg.attention_head_dim = v as usize; }
                    if let Some(v) = config["joint_attention_dim"].as_u64() { cfg.joint_attention_dim = v as usize; }
                    if let Some(v) = config["mlp_ratio"].as_f64() { cfg.mlp_ratio = v as f32; }
                    if let Some(v) = config["rope_theta"].as_f64() { cfg.rope_theta = v as f32; }
                    if let Some(v) = config["guidance_embeds"].as_bool() { cfg.has_guidance_embed = v; }
                }
            }
            return Ok(cfg);
        }
        match src {
            WeightSource::Safetensors { config, .. } if config.is_object() => {
                if let Some(v) = config["in_channels"].as_u64() { cfg.in_channels = v as usize; }
                if let Some(v) = config["cond_in_channels"].as_u64() { cfg.cond_in_channels = v as usize; }
                if let Some(v) = config["num_layers"].as_u64() { cfg.num_layers = v as usize; }
                if let Some(v) = config["num_single_layers"].as_u64() { cfg.num_single_layers = v as usize; }
                if let Some(v) = config["num_attention_heads"].as_u64() { cfg.num_attention_heads = v as usize; }
                if let Some(v) = config["attention_head_dim"].as_u64() { cfg.attention_head_dim = v as usize; }
                if let Some(v) = config["joint_attention_dim"].as_u64() { cfg.joint_attention_dim = v as usize; }
                if let Some(v) = config["timestep_channels"].as_u64() { cfg.timestep_channels = v as usize; }
                if let Some(v) = config["mlp_ratio"].as_f64() { cfg.mlp_ratio = v as f32; }
                if let Some(v) = config["rope_theta"].as_f64() { cfg.rope_theta = v as f32; }
                if let Some(v) = config["eps"].as_f64() { cfg.eps = v as f32; }
                if let Some(v) = config["flow_map"].as_bool() { cfg.flow_map = v; }
                if let Some(arr) = config["axes_dims_rope"].as_array() {
                    if arr.len() == 4 {
                        for i in 0..4 {
                            cfg.axes_dims_rope[i] = arr[i].as_u64().unwrap_or(32) as usize;
                        }
                    }
                }
            }
            _ => {
                cfg.flow_map = src.has_tensor("target_timestep_embedder.linear_1.weight")
                    || src.has_tensor("ref_time_in.in_layer.weight");
                let mut nl = 0usize;
                while src.has_tensor(&format!("mode_blocks.image.{nl}.attn.to_q.weight"))
                    || src.has_tensor(&format!("content_mode_blocks.image.{nl}.q_proj.weight"))
                {
                    nl += 1;
                }
                if nl > 0 {
                    cfg.num_layers = nl;
                }
                let mut ns = 0usize;
                while src.has_tensor(&format!("single_transformer_blocks.{ns}.attn.to_q.weight"))
                    || src.has_tensor(&format!("single_blocks.{ns}.q_proj.weight"))
                {
                    ns += 1;
                }
                if ns > 0 {
                    cfg.num_single_layers = ns;
                }
            }
        }
        if !cfg.flow_map {
            cfg.default_steps = 50;
            cfg.default_guidance = 3.5;
        }
        Ok(cfg)
    }
}

#[derive(Debug, Clone)]
pub struct VaeConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub latent_channels: usize,
    pub block_out_channels: Vec<usize>,
    pub layers_per_block: usize,
    pub norm_num_groups: usize,
    pub batch_norm_eps: f32,
    pub scaling_factor: f32,
    pub shift_factor: f32,
}

impl Default for VaeConfig {
    fn default() -> Self {
        Self {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 32,
            block_out_channels: vec![128, 256, 512, 512],
            layers_per_block: 2,
            norm_num_groups: 32,
            batch_norm_eps: 1e-4,
            scaling_factor: 0.3611,
            shift_factor: 0.1159,
        }
    }
}

impl VaeConfig {
    pub fn from_dir(dir: &Path) -> Self {
        let mut cfg = Self::default();
        let p = dir.join("config.json");
        if let Ok(raw) = std::fs::read_to_string(p) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
                if let Some(x) = v["latent_channels"].as_u64() { cfg.latent_channels = x as usize; }
                if let Some(x) = v["layers_per_block"].as_u64() { cfg.layers_per_block = x as usize; }
                if let Some(x) = v["norm_num_groups"].as_u64() { cfg.norm_num_groups = x as usize; }
                if let Some(x) = v["batch_norm_eps"].as_f64() { cfg.batch_norm_eps = x as f32; }
                if let Some(x) = v["scaling_factor"].as_f64() { cfg.scaling_factor = x as f32; }
                if let Some(x) = v["shift_factor"].as_f64() { cfg.shift_factor = x as f32; }
                if let Some(arr) = v["decoder_block_out_channels"].as_array().or_else(|| v["block_out_channels"].as_array()) {
                    let chs: Vec<usize> = arr.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect();
                    if !chs.is_empty() {
                        cfg.block_out_channels = chs;
                    }
                }
            }
        }
        cfg
    }
}
