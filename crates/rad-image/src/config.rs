use anyhow::Result;
use rad_core::weights::WeightSource;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FluxArch {
    Flux3,
    Flux2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PromptTemplate {
    Qwen3,
    Mistral,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Flux3Config {
    pub arch: FluxArch,
    pub prompt_template: PromptTemplate,
    pub in_channels: usize,
    pub cond_in_channels: usize,
    pub num_layers: usize,
    pub num_single_layers: usize,
    pub num_attention_heads: usize,
    pub attention_head_dim: usize,
    pub joint_attention_dim: usize,
    pub timestep_channels: usize,
    pub mlp_ratio: f32,
    pub axes_dims_rope: [usize; 4],
    pub rope_theta: f32,
    pub eps: f32,
    pub flow_map: bool,
    pub has_guidance_embed: bool,
    pub shift: f32,
    pub default_steps: usize,
    pub default_guidance: f32,
    pub image_rope_scale: f32,
    pub pad_multiple: usize,
    pub text_out_layers: Vec<usize>,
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
            num_attention_heads: 24,
            attention_head_dim: 128,
            joint_attention_dim: 20480,
            timestep_channels: 256,
            mlp_ratio: 3.0,
            axes_dims_rope: [32, 32, 32, 32],
            rope_theta: 10000.0,
            eps: 1e-6,
            flow_map: true,
            has_guidance_embed: false,
            shift: 6.93,
            default_steps: 16,
            default_guidance: 1.0,
            image_rope_scale: 0.5,
            pad_multiple: 80,
            text_out_layers: vec![4, 8, 12, 16, 20, 24, 28, 32],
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
                cfg.prompt_template = PromptTemplate::Qwen3;
                cfg.text_out_layers = vec![9, 18, 27];
                cfg.default_steps = if cfg.has_guidance_embed { 28 } else { 4 };
                cfg.default_guidance = if cfg.has_guidance_embed { 4.0 } else { 1.0 };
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
                if let Some(arr) = v["block_out_channels"].as_array() {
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
