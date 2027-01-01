use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ModelModality {
    Llm,
    Drafter,
    Image,
    Video,
    Audio,
    ThreeD,
    Decision,
}

impl ModelModality {
    pub(crate) fn as_str(&self) -> &'static str {
        match self {
            ModelModality::Llm => "llm",
            ModelModality::Drafter => "drafter",
            ModelModality::Image => "image",
            ModelModality::Video => "video",
            ModelModality::Audio => "audio",
            ModelModality::ThreeD => "3d",
            ModelModality::Decision => "decision",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ModelAliasEntry {
    pub(crate) name: &'static str,
    pub(crate) aliases: &'static [&'static str],
    pub(crate) modality: ModelModality,
    pub(crate) repo: &'static str,
    pub(crate) files: &'static [&'static str],
    pub(crate) primary_file: Option<&'static str>,
    pub(crate) companion_repo: Option<&'static str>,
    pub(crate) companion_dir: Option<&'static str>,
    pub(crate) prefer_q8: bool,
    pub(crate) description: &'static str,
}

pub(crate) const MODEL_REGISTRY: &[ModelAliasEntry] = &[
    ModelAliasEntry {
        name: "trellis-2",
        aliases: &["trellis2", "trellis", "trellis-2-4b"],
        modality: ModelModality::ThreeD,
        repo: "Comfy-Org/TRELLIS.2",
        files: &[
            "clip_vision/dino_v3_vit_l.safetensors",
            "diffusion_models/trellis_2_bf16.safetensors",
            "vae/trellis_2_shape_vae_bf16.safetensors",
            "vae/trellis_2_texture_vae_bf16.safetensors",
        ],
        primary_file: Some("diffusion_models/trellis_2_bf16.safetensors"),
        companion_repo: None,
        companion_dir: None,
        prefer_q8: true,
        description: "Microsoft TRELLIS.2-4B O-Voxel Image-to-3D with full PBR materials (ComfyUI safetensors)",
    },
    ModelAliasEntry {
        name: "direct3d-v3",
        aliases: &["direct3d", "d3dv3", "direct3d-v3-512"],
        modality: ModelModality::ThreeD,
        repo: "wushuang98/Direct3D-V3",
        files: &[
            "model_index.json",
            "shape_transformers_512/config.json",
            "shape_transformers_512/model.safetensors",
        ],
        primary_file: Some("shape_transformers_512"),
        companion_repo: None,
        companion_dir: None,
        prefer_q8: true,
        description: "Direct3D-V3 Latent-Free Voxel SDF Diffusion Transformer (512/1024/1536)",
    },
    ModelAliasEntry {
        name: "z-image-turbo",
        aliases: &["zimage", "z-image", "zimage-turbo", "z-image-turbo:q8"],
        modality: ModelModality::Image,
        repo: "Tongyi-MAI/Z-Image-Turbo",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: true,
        description: "Z-Image-Turbo 6B S3-DiT (8-step, 31.88 dB PSNR vs Diffusers BF16)",
    },
    ModelAliasEntry {
        name: "z-image-turbo-gguf",
        aliases: &["zimage-gguf", "z-image-turbo:q4"],
        modality: ModelModality::Image,
        repo: "unsloth/Z-Image-Turbo-GGUF",
        files: &["z-image-turbo-Q4_K_M.gguf"],
        primary_file: Some("z-image-turbo-Q4_K_M.gguf"),
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Z-Image-Turbo compact Q4_K_M GGUF DiT (pair with --vae & --text-encoder)",
    },
    ModelAliasEntry {
        name: "qwen-image-2.1-turbo",
        aliases: &["qwen21-turbo", "qwen-2.1-turbo", "qwen-image-2.1-turbo:q8"],
        modality: ModelModality::Image,
        repo: "Qwen/Qwen-Image-2.1-Turbo",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: true,
        description: "Qwen-Image-2.1-Turbo 7B DiT (8-step, 64-ch RGBA VAE, Prefix KV Cache)",
    },
    ModelAliasEntry {
        name: "qwen-image-2.1",
        aliases: &["qwen21", "qwen-2.1"],
        modality: ModelModality::Image,
        repo: "Qwen/Qwen-Image-2.1",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: true,
        description: "Qwen-Image-2.1 Base 7B DiT (64-ch RGBA VAE, Qwen3-VL-8B TE)",
    },
    ModelAliasEntry {
        name: "flux3-klein",
        aliases: &["flux-3-klein", "flux-3-image-klein", "flux3"],
        modality: ModelModality::Image,
        repo: "black-forest-labs/flux-3-image-klein",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "FLUX.3 Image Klein 5.6B (text-to-image + multi-image edit up to 4K)",
    },
    ModelAliasEntry {
        name: "flux3-klein-base",
        aliases: &["flux-3-klein-base", "flux-3-image-klein-base"],
        modality: ModelModality::Image,
        repo: "black-forest-labs/flux-3-image-klein-base",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "FLUX.3 Image Klein 5.6B Base (undistilled CFG checkpoint)",
    },
    ModelAliasEntry {
        name: "flux3-klein-pup",
        aliases: &["flux-3-klein-pup", "flux-3-upsampler"],
        modality: ModelModality::Llm,
        repo: "black-forest-labs/flux-3-image-klein-pup",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "FLUX.3 Image Klein 9B Prompt Upsampler (Qwen3.5-9B VLM for layout & multi-ref editing)",
    },
    ModelAliasEntry {
        name: "flux2-klein",
        aliases: &["flux-2-klein", "flux2-klein-4b", "flux-2-klein-4b"],
        modality: ModelModality::Image,
        repo: "black-forest-labs/FLUX.2-klein-4B",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "FLUX.2 Klein 4B distilled image generator & editor",
    },
    ModelAliasEntry {
        name: "flux2-klein-9b",
        aliases: &["flux-2-klein-9b"],
        modality: ModelModality::Image,
        repo: "black-forest-labs/FLUX.2-klein-9B",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "FLUX.2 Klein 9B distilled image generator & editor",
    },
    ModelAliasEntry {
        name: "flux2-dev",
        aliases: &["flux-2-dev", "flux2"],
        modality: ModelModality::Image,
        repo: "black-forest-labs/FLUX.2-dev",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "FLUX.2 Dev 32B (Mistral-Small-3.2 TE, auto TE offload on 32 GB GPUs)",
    },
    ModelAliasEntry {
        name: "inkling-2-mini",
        aliases: &["inkling2", "inkling", "inkling-2-mini:q4"],
        modality: ModelModality::Llm,
        repo: "unsloth/Inkling-2-Mini-GGUF",
        files: &["Inkling-2-Mini-UD-Q4_K_XL-v2.gguf", "mmproj-F16.gguf"],
        primary_file: Some("Inkling-2-Mini-UD-Q4_K_XL-v2.gguf"),
        companion_repo: Some("incoai/Inkling-2-Mini-DFlash2"),
        companion_dir: Some("dflash2"),
        prefer_q8: false,
        description: "Inkling-2-Mini 26B MoE + Vision mmproj + DFlash 2 drafter",
    },
    ModelAliasEntry {
        name: "lfm3-1.7b",
        aliases: &["lfm3", "liquid-lfm3"],
        modality: ModelModality::Llm,
        repo: "LiquidAI/LFM3-1.7B-GGUF",
        files: &["LFM3-1.7B-QAD-Q4_0.gguf", "tokenizer.json"],
        primary_file: Some("LFM3-1.7B-QAD-Q4_0.gguf"),
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "LiquidAI LFM3-1.7B Tri-Hybrid (ShortConv + SWA + Partial-RoPE GQA)",
    },
    ModelAliasEntry {
        name: "bonsai-1.7b",
        aliases: &["ternary-bonsai-1.7b", "bonsai1.7b"],
        modality: ModelModality::Llm,
        repo: "prism-ml/Ternary-Bonsai-1.7B-gguf",
        files: &["Ternary-Bonsai-1.7B-PQ2_0.gguf"],
        primary_file: Some("Ternary-Bonsai-1.7B-PQ2_0.gguf"),
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "PrismML Ternary-Bonsai-1.7B native 2-bit PQ2_0 (442 MB)",
    },
    ModelAliasEntry {
        name: "bonsai-2.5-27b",
        aliases: &["ternary-bonsai-2.5-27b", "bonsai27b"],
        modality: ModelModality::Llm,
        repo: "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
        files: &["Ternary-Bonsai-2.5-27B-PQ2_0.gguf"],
        primary_file: Some("Ternary-Bonsai-2.5-27B-PQ2_0.gguf"),
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "PrismML Ternary-Bonsai-2.5-27B Hybrid GDN + Hadamard PQ2_0",
    },
    ModelAliasEntry {
        name: "loyal-6gb",
        aliases: &["loyalai-6gb", "loyal-27b-tq1"],
        modality: ModelModality::Llm,
        repo: "LoyalAI/loyal-6gb",
        files: &["Loyal-6GB.gguf"],
        primary_file: Some("Loyal-6GB.gguf"),
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "LoyalAI 6GB TQ1_0 ternary Qwen3.5-27B with explicit-post Prism Hadamard rotation",
    },
    ModelAliasEntry {
        name: "nemochonk-nano-95b",
        aliases: &["nemochonk", "nemochonk-nano", "nemochonk-95b-a7b"],
        modality: ModelModality::Llm,
        repo: "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Mistral NemoChonk-Nano-95B-A7B Hybrid Mamba2/DSA + 512x10 MXFP4 MoE + Wide Residual (1M ctx)",
    },
    ModelAliasEntry {
        name: "qwen3.8-27b",
        aliases: &["qwen3.8-27b-ubtree", "qwen38-27b"],
        modality: ModelModality::Llm,
        repo: "unsloth/Qwen3.8-27B-GGUF",
        files: &["Qwen3.8-27B-Q4_K_M.gguf"],
        primary_file: Some("Qwen3.8-27B-Q4_K_M.gguf"),
        companion_repo: Some("inclusionAI/Qwen3.8-27B-UBTree"),
        companion_dir: Some("ubtree"),
        prefer_q8: false,
        description: "Qwen3.8-27B Hybrid GDN/GQA + inclusionAI UBTree speculative drafter",
    },
    ModelAliasEntry {
        name: "qwen3.8-flash-next",
        aliases: &["qwen38-flash-next", "qwen4exp", "qwen3.8-flash"],
        modality: ModelModality::Llm,
        repo: "unsloth/Qwen3.8-Flash-Next-GGUF",
        files: &[],
        primary_file: Some("Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"),
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Qwen3.8-Flash-Next 125B-A6B (48L GDN/QSA + 4-stream HC + 512x10 MoE, 1x/2x Spark)",
    },
    ModelAliasEntry {
        name: "qwen4-35b-a3b",
        aliases: &["qwen4-35b", "qwen4", "qwen4-moe"],
        modality: ModelModality::Llm,
        repo: "unsloth/Qwen4-35B-A3B-GGUF",
        files: &[
            "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
            "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
        ],
        primary_file: Some("UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"),
        companion_repo: Some("RadixArk/Qwen4-35B-A3B-Dflash2"),
        companion_dir: Some("dflash2"),
        prefer_q8: false,
        description: "Qwen4-35B-A3B (40L GDN/QSA + 4-stream HC + PLE + 256x8 MoE + HC-MTP, 1M ctx w/ TQ3/TQ4)",
    },
    ModelAliasEntry {
        name: "luceqwen4-35b-fast",
        aliases: &["luceqwen4-fast", "luceqwen4", "luceqwen4-35b", "luce-qwen4-fast", "luce-qwen4"],
        modality: ModelModality::Llm,
        repo: "Lucebox/LuceQwen4-35B-Fast-GGUF",
        files: &[
            "UD-Q4_K_XL/LuceQwen4-35B-Fast-UD-Q4_K_XL-00001-of-00002.gguf",
            "UD-Q4_K_XL/LuceQwen4-35B-Fast-UD-Q4_K_XL-00002-of-00002.gguf",
        ],
        primary_file: Some("UD-Q4_K_XL/LuceQwen4-35B-Fast-UD-Q4_K_XL-00001-of-00002.gguf"),
        companion_repo: Some("RadixArk/Qwen4-35B-A3B-Dflash2"),
        companion_dir: Some("dflash2"),
        prefer_q8: false,
        description: "LuceQwen4-35B-Fast UD-Q4_K_XL (36.2 GB: 24.7 GB GPU + 11.5 GB PLE · 32GB GPU / Blackhole / R9700 · concise-reasoning + MTP + DFlash2)",
    },
    ModelAliasEntry {
        name: "luceqwen4-35b-fast-iq4nl",
        aliases: &["luceqwen4-fast:iq4nl", "luceqwen4-iq4nl", "luce-qwen4-fast:iq4nl"],
        modality: ModelModality::Llm,
        repo: "Lucebox/LuceQwen4-35B-Fast-GGUF",
        files: &[
            "IQ4_NL/LuceQwen4-35B-Fast-IQ4_NL-00001-of-00002.gguf",
            "IQ4_NL/LuceQwen4-35B-Fast-IQ4_NL-00002-of-00002.gguf",
        ],
        primary_file: Some("IQ4_NL/LuceQwen4-35B-Fast-IQ4_NL-00001-of-00002.gguf"),
        companion_repo: Some("RadixArk/Qwen4-35B-A3B-Dflash2"),
        companion_dir: Some("dflash2"),
        prefer_q8: false,
        description: "LuceQwen4-35B-Fast IQ4_NL (32.2 GB: 20.7 GB GPU + 11.5 GB PLE · 24GB+ GPU · concise-reasoning + MTP + DFlash2)",
    },
    ModelAliasEntry {
        name: "luceqwen4-35b-fast-q8",
        aliases: &["luceqwen4-fast:q8", "luceqwen4-q8", "luce-qwen4-fast:q8"],
        modality: ModelModality::Llm,
        repo: "Lucebox/LuceQwen4-35B-Fast-GGUF",
        files: &[
            "Q8_0/LuceQwen4-35B-Fast-Q8_0-00001-of-00002.gguf",
            "Q8_0/LuceQwen4-35B-Fast-Q8_0-00002-of-00002.gguf",
        ],
        primary_file: Some("Q8_0/LuceQwen4-35B-Fast-Q8_0-00001-of-00002.gguf"),
        companion_repo: Some("RadixArk/Qwen4-35B-A3B-Dflash2"),
        companion_dir: Some("dflash2"),
        prefer_q8: true,
        description: "LuceQwen4-35B-Fast Q8_0 (60.0 GB: 38.2 GB GPU + 21.8 GB PLE · 64GB+ Unified / 2x GPU · concise-reasoning + MTP + DFlash2)",
    },
    ModelAliasEntry {
        name: "qwen4-35b-a3b-gsq-iq3xxs",
        aliases: &["qwen4-gsq-iq3xxs", "qwen4-gsq-3.25", "qwen4-gsq", "qwen4-35b-gsq"],
        modality: ModelModality::Llm,
        repo: "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        files: &[
            "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
            "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
        ],
        primary_file: Some("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"),
        companion_repo: Some("RadixArk/Qwen4-35B-A3B-Dflash2"),
        companion_dir: Some("dflash2"),
        prefer_q8: false,
        description: "Qwen4-35B-A3B ISTA-DASLab GSQ-RCO IQ3_XXS (3.25bpw non-uniform, 99.6% base recovery + Q8_0 n-gram)",
    },
    ModelAliasEntry {
        name: "qwen4-35b-a3b-gsq-iq3s",
        aliases: &["qwen4-gsq-iq3s", "qwen4-gsq-3.50"],
        modality: ModelModality::Llm,
        repo: "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        files: &[
            "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
            "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
        ],
        primary_file: Some("Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"),
        companion_repo: Some("RadixArk/Qwen4-35B-A3B-Dflash2"),
        companion_dir: Some("dflash2"),
        prefer_q8: false,
        description: "Qwen4-35B-A3B ISTA-DASLab GSQ-RCO IQ3_S (3.50bpw non-uniform, 99.1% base recovery + Q8_0 n-gram)",
    },
    ModelAliasEntry {
        name: "qwen4-35b-a3b-gsq-q2kxl",
        aliases: &["qwen4-gsq-q2kxl", "qwen4-gsq-3.00"],
        modality: ModelModality::Llm,
        repo: "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        files: &[
            "Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf",
            "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
        ],
        primary_file: Some("Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf"),
        companion_repo: Some("RadixArk/Qwen4-35B-A3B-Dflash2"),
        companion_dir: Some("dflash2"),
        prefer_q8: false,
        description: "Qwen4-35B-A3B ISTA-DASLab GSQ-RCO Q2_K_XL (3.00bpw non-uniform, 97.7% base recovery + Q8_0 n-gram)",
    },
    ModelAliasEntry {
        name: "qwen4-35b-a3b-gsq-iq2s",
        aliases: &["qwen4-gsq-iq2s", "qwen4-gsq-2.75"],
        modality: ModelModality::Llm,
        repo: "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        files: &[
            "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
            "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
        ],
        primary_file: Some("Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"),
        companion_repo: Some("RadixArk/Qwen4-35B-A3B-Dflash2"),
        companion_dir: Some("dflash2"),
        prefer_q8: false,
        description: "Qwen4-35B-A3B ISTA-DASLab GSQ-RCO IQ2_S (2.75bpw ultra-compact, 11.9 GB GPU + Q8_0 n-gram)",
    },
    ModelAliasEntry {
        name: "swift-qwen4-35b-a3b",
        aliases: &["swift-qwen4", "ukisai-swift-qwen4"],
        modality: ModelModality::Llm,
        repo: "ukisai/Swift-Qwen4-35B-A3B",
        files: &[],
        primary_file: None,
        companion_repo: Some("RadixArk/Qwen4-35B-A3B-Dflash2"),
        companion_dir: Some("dflash2"),
        prefer_q8: false,
        description: "ukisai Swift-Qwen4-35B-A3B post-trained Qwen4 MoE (full precision safetensors + DFlash 2)",
    },
    ModelAliasEntry {
        name: "swift-qwen4-35b-a3b-gsq-iq2s",
        aliases: &["swift-qwen4-iq2s", "swift-qwen4-16gb", "swift-qwen4-gsq"],
        modality: ModelModality::Llm,
        repo: "ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF",
        files: &[
            "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
            "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf_file",
        ],
        primary_file: Some("Swift-Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"),
        companion_repo: Some("RadixArk/Qwen4-35B-A3B-Dflash2"),
        companion_dir: Some("dflash2"),
        prefer_q8: false,
        description: "ukisai Swift-Qwen4-35B-A3B GSQ-RCO IQ2_S (35.1 GB: 13.4 GB GPU + 21.8 GB Q8_0 n-gram · 16GB GPU / RTX 5080 + DFlash2)",
    },
    ModelAliasEntry {
        name: "swift-qwen4-35b-a3b-gsq-q4ks",
        aliases: &["swift-qwen4-q4ks", "swift-qwen4-24gb", "swift-qwen4-gsq-q4"],
        modality: ModelModality::Llm,
        repo: "ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF",
        files: &[
            "Swift-Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf",
            "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf_file",
        ],
        primary_file: Some("Swift-Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf"),
        companion_repo: Some("RadixArk/Qwen4-35B-A3B-Dflash2"),
        companion_dir: Some("dflash2"),
        prefer_q8: false,
        description: "ukisai Swift-Qwen4-35B-A3B GSQ-RCO Q4_K_S (42.7 GB: 20.9 GB GPU + 21.8 GB Q8_0 n-gram · 24-32GB GPU + DFlash2)",
    },
    ModelAliasEntry {
        name: "swift-qwen4-35b-uncensored",
        aliases: &[
            "swift-qwen4-uncensored",
            "swift-qwen4-heretic",
            "swift-qwen4-35b-heretic",
            "swift-qwen4-35b-a3b-uncensored",
            "swift-qwen4-35b-uncensored:q4xl",
        ],
        modality: ModelModality::Llm,
        repo: "OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF",
        files: &[
            "Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-Q4_K_XL-00001-of-00002.gguf",
            "Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-Q4_K_XL-00002-of-00002.gguf",
        ],
        primary_file: Some("Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-Q4_K_XL-00001-of-00002.gguf"),
        companion_repo: Some("RadixArk/Qwen4-35B-A3B-Dflash2"),
        companion_dir: Some("dflash2"),
        prefer_q8: false,
        description: "Abliterated Swift-Qwen4-35B-A3B Heretic UD-Q4_K_XL (36.2 GB: 24.7 GB GPU + 11.5 GB PLE · 32GB GPU / Blackhole p150a / R9700 / Mac)",
    },
    ModelAliasEntry {
        name: "swift-qwen4-35b-uncensored-iq4xs",
        aliases: &[
            "swift-qwen4-uncensored-iq4xs",
            "swift-qwen4-heretic-iq4xs",
            "swift-qwen4-35b-uncensored:iq4xs",
        ],
        modality: ModelModality::Llm,
        repo: "OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF",
        files: &[
            "Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-IQ4_XS-00001-of-00002.gguf",
            "Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-IQ4_XS-00002-of-00002.gguf",
        ],
        primary_file: Some("Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-IQ4_XS-00001-of-00002.gguf"),
        companion_repo: Some("RadixArk/Qwen4-35B-A3B-Dflash2"),
        companion_dir: Some("dflash2"),
        prefer_q8: false,
        description: "Abliterated Swift-Qwen4-35B-A3B Heretic UD-IQ4_XS (32.0 GB: 20.5 GB GPU + 11.5 GB PLE · 24GB+ GPU)",
    },
    ModelAliasEntry {
        name: "swift-qwen4-35b-uncensored-iq2s",
        aliases: &[
            "swift-qwen4-uncensored-iq2s",
            "swift-qwen4-uncensored-16gb",
            "swift-qwen4-heretic-iq2s",
            "swift-qwen4-35b-uncensored:iq2s",
        ],
        modality: ModelModality::Llm,
        repo: "OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF",
        files: &[
            "Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
            "Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ2_S-00002-of-00002.gguf",
        ],
        primary_file: Some("Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ2_S-00001-of-00002.gguf"),
        companion_repo: Some("RadixArk/Qwen4-35B-A3B-Dflash2"),
        companion_dir: Some("dflash2"),
        prefer_q8: false,
        description: "Abliterated Swift-Qwen4-35B-A3B Heretic GSQ-RCO IQ2_S (24.9 GB: 13.4 GB GPU + 11.5 GB PLE · 16GB GPU / RTX 5080)",
    },
    ModelAliasEntry {
        name: "qwen4-35b-uncensored",
        aliases: &[
            "qwen4-35b-a3b-uncensored",
            "qwen4-uncensored",
            "qwen4-abliterated",
            "qwen4-35b-abliterated",
            "qwen4-35b-uncensored:q4",
        ],
        modality: ModelModality::Llm,
        repo: "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
        files: &[
            "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf",
            "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00002-of-00002.gguf",
        ],
        primary_file: Some("Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf"),
        companion_repo: Some("RadixArk/Qwen4-35B-A3B-Dflash2"),
        companion_dir: Some("dflash2"),
        prefer_q8: false,
        description: "AtomicChat Uncensored Qwen4-35B-A3B AD-Q4_K_M (38.6 GB: 24.5 GB GPU + 14.1 GB PLE · 32GB GPU / Blackhole / R9700 / Mac)",
    },
    ModelAliasEntry {
        name: "qwen4-35b-uncensored-iq2xs",
        aliases: &[
            "qwen4-uncensored-16gb",
            "qwen4-uncensored-iq2xs",
            "qwen4-35b-uncensored:iq2xs",
        ],
        modality: ModelModality::Llm,
        repo: "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
        files: &[
            "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf",
            "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00002-of-00002.gguf",
        ],
        primary_file: Some("Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf"),
        companion_repo: Some("RadixArk/Qwen4-35B-A3B-Dflash2"),
        companion_dir: Some("dflash2"),
        prefer_q8: false,
        description: "AtomicChat Uncensored Qwen4-35B-A3B AD-IQ2_XS (24.2 GB: 12.7 GB GPU + 11.5 GB PLE · 16GB GPU / RTX 5080)",
    },
    ModelAliasEntry {
        name: "deepseek-v4.1-flash-uncensored-janght3",
        aliases: &[
            "deepseek-v4.1-uncensored",
            "ds4.1-uncensored",
            "ds4-uncensored",
            "deepseek-v4.1-flash-janght3",
            "deepseek-v4.1-abliterated",
        ],
        modality: ModelModality::Llm,
        repo: "dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT3.0",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "DealignAI DeepSeek-V4.1-Flash-1214 Uncensored JANGHT 3.0 (412 GB w/ 203 GB Engram + DSpark · 2x DGX Spark TP=2 / 256GB+ · 1M ctx)",
    },
    ModelAliasEntry {
        name: "deepseek-v4.1-flash-uncensored-janght1.4",
        aliases: &[
            "deepseek-v4.1-uncensored-1.4",
            "ds4.1-uncensored-1.4",
            "deepseek-v4.1-flash-janght1.4",
            "deepseek-v4.1-abliterated-1.4",
        ],
        modality: ModelModality::Llm,
        repo: "dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT1.4",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "DealignAI DeepSeek-V4.1-Flash-1214 Uncensored JANGHT 1.4 (305 GB w/ 203 GB Engram + DSpark · 1x DGX Spark 128GB / M5 Max 128GB · 1M ctx)",
    },
    ModelAliasEntry {
        name: "qwen4-35b-a3b-oq4e-mtp",
        aliases: &["qwen4-oq4e", "qwen4-mlx", "qwen4-35b-mlx"],
        modality: ModelModality::Llm,
        repo: "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Qwen4-35B-A3B MLX oQ4e-mtp safetensors (native 4-bit MLX + embedded HC-MTP drafter, all backends)",
    },
    ModelAliasEntry {
        name: "qwen4-35b-a3b-tfq-micro",
        aliases: &["qwen4-tfq-micro", "qwen4-tfq"],
        modality: ModelModality::Llm,
        repo: "TensorFold/Qwen4-35B-A3B-TFQ-Micro-2.00bpw",
        files: &[],
        primary_file: None,
        companion_repo: Some("RadixArk/Qwen4-35B-A3B-Dflash2"),
        companion_dir: Some("dflash2"),
        prefer_q8: false,
        description: "Qwen4-35B-A3B TensorFold TFQ-Micro 2.00bpw (.tffp6 pure-ALU MoE + CPU mmap PLE, Metal/ROCm/CUDA)",
    },
    ModelAliasEntry {
        name: "qwen4-35b-a3b-tfq-balanced",
        aliases: &["qwen4-tfq-balanced"],
        modality: ModelModality::Llm,
        repo: "TensorFold/Qwen4-35B-A3B-TFQ-Balanced-3.00bpw",
        files: &[],
        primary_file: None,
        companion_repo: Some("RadixArk/Qwen4-35B-A3B-Dflash2"),
        companion_dir: Some("dflash2"),
        prefer_q8: false,
        description: "Qwen4-35B-A3B TensorFold TFQ-Balanced 3.00bpw (.tffp6 pure-ALU MoE + CPU mmap PLE, Metal/ROCm/CUDA)",
    },
    ModelAliasEntry {
        name: "ornith-1.5-35b",
        aliases: &["ornith1.5-35b", "ornith-1.5-35b-a3b", "ornith1.5-35b-a3b", "ornith15"],
        modality: ModelModality::Llm,
        repo: "unsloth/Ornith-1.5-35B-A3B-GGUF",
        files: &["Ornith-1.5-35B-A3B-Q4_K_M.gguf"],
        primary_file: Some("Ornith-1.5-35B-A3B-Q4_K_M.gguf"),
        companion_repo: None,
        companion_dir: Some("dflash2"),
        prefer_q8: false,
        description: "Ornith-1.5-35B-A3B Hybrid GDN/GQA 256x8 MoE + embedded MTP / DFlash",
    },
    ModelAliasEntry {
        name: "qwen3.6-35b-a3b",
        aliases: &["qwen36-35b", "qwen3.6-35b"],
        modality: ModelModality::Llm,
        repo: "unsloth/Qwen3.6-35B-A3B-GGUF",
        files: &["Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"],
        primary_file: Some("Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"),
        companion_repo: Some("z-lab/Qwen3.6-35B-A3B-DFlash"),
        companion_dir: Some("dflash2"),
        prefer_q8: false,
        description: "Qwen3.6-35B-A3B Hybrid GDN/GQA 256x8 MoE + DFlash/MTP",
    },
    ModelAliasEntry {
        name: "muse-glimmer-1.5-30b",
        aliases: &["muse-glimmer", "muse-glimmer-1.5", "glimmer-1.5", "glimmer"],
        modality: ModelModality::Llm,
        repo: "unsloth/Muse-Glimmer-1.5-30B-GGUF",
        files: &[
            "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",
            "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
            "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
        ],
        primary_file: Some("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"),
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Meta Muse-Glimmer-1.5-30B UD-Q4_K_XL (52L SWA/NoPE Gated Attn + ViT-G/14 Vision + DFlash-2)",
    },
    ModelAliasEntry {
        name: "muse-glimmer-1.5-30b-q8",
        aliases: &["muse-glimmer:q8", "glimmer-1.5:q8"],
        modality: ModelModality::Llm,
        repo: "unsloth/Muse-Glimmer-1.5-30B-GGUF",
        files: &[
            "Muse-Glimmer-1.5-30B-Q8_0.gguf",
            "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
            "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
        ],
        primary_file: Some("Muse-Glimmer-1.5-30B-Q8_0.gguf"),
        companion_repo: None,
        companion_dir: None,
        prefer_q8: true,
        description: "Meta Muse-Glimmer-1.5-30B Q8_0 (52L SWA/NoPE Gated Attn + ViT-G/14 Vision + DFlash-2)",
    },
    ModelAliasEntry {
        name: "muse-glimmer-1.5-30b-nvfp4",
        aliases: &["muse-glimmer:nvfp4", "glimmer-1.5:nvfp4"],
        modality: ModelModality::Llm,
        repo: "unsloth/Muse-Glimmer-1.5-30B-GGUF",
        files: &[
            "Muse-Glimmer-1.5-30B-NVFP4.gguf",
            "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
            "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
        ],
        primary_file: Some("Muse-Glimmer-1.5-30B-NVFP4.gguf"),
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Meta Muse-Glimmer-1.5-30B NVFP4 (52L SWA/NoPE Gated Attn + ViT-G/14 Vision + DFlash-2)",
    },
    ModelAliasEntry {
        name: "muse-glimmer-1.5-30b-uncensored",
        aliases: &[
            "muse-glimmer-uncensored",
            "glimmer-1.5-uncensored",
            "glimmer-uncensored",
            "muse-glimmer-abliterated",
        ],
        modality: ModelModality::Llm,
        repo: "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF",
        files: &[
            "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf",
            "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf",
            "mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf",
        ],
        primary_file: Some("Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf"),
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "AtomicChat Uncensored Muse-Glimmer-1.5-30B Q4_K_M (22.4 GB: 16.9 GB LLM + 1.6 GB DFlash + 3.8 GB ViT mmproj · 24-32GB GPU)",
    },
    ModelAliasEntry {
        name: "muse-glimmer-1.5-30b-uncensored-iq2s",
        aliases: &[
            "muse-glimmer-uncensored-16gb",
            "muse-glimmer-uncensored-iq2s",
            "glimmer-uncensored-16gb",
        ],
        modality: ModelModality::Llm,
        repo: "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF",
        files: &[
            "Muse-Glimmer-1.5-30B-Uncensored-IQ2_S.gguf",
            "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf",
        ],
        primary_file: Some("Muse-Glimmer-1.5-30B-Uncensored-IQ2_S.gguf"),
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "AtomicChat Uncensored Muse-Glimmer-1.5-30B IQ2_S (10.7 GB: 9.1 GB LLM + 1.6 GB DFlash · 12-16GB GPU / RTX 5080)",
    },
    ModelAliasEntry {
        name: "ernie-5.5-flash",
        aliases: &["ernie5.5-flash", "ernie-5.5", "ernie55"],
        modality: ModelModality::Llm,
        repo: "baidu/ERNIE-5.5-Flash-Preview",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Baidu ERNIE-5.5-Flash-Preview (43L dsv4_hybrid CSA2+MQA-DSA + 4-stream mHC + 512x10 MoE + SiTU)",
    },
    ModelAliasEntry {
        name: "glm-5.3-flash",
        aliases: &["glm5.3-flash", "glm5-next", "glm-5.3"],
        modality: ModelModality::Llm,
        repo: "Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold",
        files: &[],
        primary_file: None,
        companion_repo: Some("incoai/GLM-5.3-Flash-DFlash2"),
        companion_dir: Some("dflash2"),
        prefer_q8: false,
        description: "GLM-5.3-Flash 320B-A18B EXL3-4bpw (45L KDA + DSA MLA-NoPE + 288x8 MoE, 2x Spark)",
    },
    ModelAliasEntry {
        name: "qwen4-35b-a3b-drafter",
        aliases: &["dflash2-qwen4-35b-a3b", "qwen4-35b-a3b-dflash2", "qwen4-35b-dstreamer", "dstreamer-qwen4-35b-a3b"],
        modality: ModelModality::Drafter,
        repo: "RadixArk/Qwen4-35B-A3B-Dflash2",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Qwen4-35B-A3B drafter weights (runs in both dStreamer and DFlash-2 modes)",
    },
    ModelAliasEntry {
        name: "muse-glimmer-1.5-30b-drafter",
        aliases: &["dflash2-muse-glimmer-1.5-30b", "muse-glimmer-dflash2", "muse-glimmer-dstreamer", "dstreamer-muse-glimmer-1.5-30b"],
        modality: ModelModality::Drafter,
        repo: "unsloth/Muse-Glimmer-1.5-30B-GGUF",
        files: &["dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"],
        primary_file: Some("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"),
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Muse-Glimmer-1.5-30B Q4_K_M drafter weights (runs in both dStreamer and DFlash-2 modes)",
    },
    ModelAliasEntry {
        name: "inkling-2-mini-drafter",
        aliases: &["dflash2-inkling-2-mini", "inkling2-dflash2", "inkling2-dstreamer"],
        modality: ModelModality::Drafter,
        repo: "incoai/Inkling-2-Mini-DFlash2",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Inkling-2-Mini drafter weights (runs in both dStreamer and DFlash-2 modes)",
    },
    ModelAliasEntry {
        name: "glm-5.3-flash-drafter",
        aliases: &["dflash2-glm-5.3-flash", "glm5.3-flash-dflash2"],
        modality: ModelModality::Drafter,
        repo: "incoai/GLM-5.3-Flash-DFlash2",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "GLM-5.3-Flash drafter weights (DFlash-2 / dStreamer)",
    },
    ModelAliasEntry {
        name: "dstreamer-qwen3-4b-k4",
        aliases: &["dstreamer-k4", "apple-dstreamer-k4"],
        modality: ModelModality::Drafter,
        repo: "apple/dStreamer",
        files: &["qwen3-4b-k4/adapter.pt", "qwen3-4b-k4/config.json"],
        primary_file: Some("qwen3-4b-k4"),
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Apple native dStreamer K=4 adapter for Qwen3-4B only (0 B draft KV)",
    },
    ModelAliasEntry {
        name: "dstreamer-qwen3-4b-gru-k16",
        aliases: &["dstreamer-gru-k16", "apple-dstreamer-gru-k16"],
        modality: ModelModality::Drafter,
        repo: "apple/dStreamer",
        files: &["qwen3-4b-gru-k16/adapter.pt", "qwen3-4b-gru-k16/head.pt", "qwen3-4b-gru-k16/config.json"],
        primary_file: Some("qwen3-4b-gru-k16"),
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Apple native dStreamer GRU K=16 adapter for Qwen3-4B only (0 B draft KV)",
    },
    ModelAliasEntry {
        name: "qwen3-4b-drafter",
        aliases: &["dflash-qwen3-4b-b16", "qwen3-4b-dflash"],
        modality: ModelModality::Drafter,
        repo: "z-lab/Qwen3-4B-DFlash-b16",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Qwen3-4B DFlash b16 drafter weights (runs in both dStreamer and DFlash-2 modes)",
    },
    ModelAliasEntry {
        name: "ling-3.0-tiny-ubtree",
        aliases: &["ling3-tiny-ubtree"],
        modality: ModelModality::Drafter,
        repo: "inclusionAI/Ling-3.0-tiny-UBTree",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "inclusionAI Ling-3.0-tiny UBTree speculative drafter checkpoint",
    },
    ModelAliasEntry {
        name: "ling-3.0-flash-ubtree",
        aliases: &["ling3-flash-ubtree"],
        modality: ModelModality::Drafter,
        repo: "inclusionAI/Ling-3.0-flash-UBTree",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "inclusionAI Ling-3.0-flash UBTree speculative drafter checkpoint",
    },
    ModelAliasEntry {
        name: "minimax-h3-turbo",
        aliases: &["h3-turbo", "minimax-h3"],
        modality: ModelModality::Video,
        repo: "udero/minimax-h3-turbo-gguf",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "MiniMax H3 Turbo 3D DiT + 36-Layer 3D VAE video generator",
    },
    ModelAliasEntry {
        name: "krea-2-turbo",
        aliases: &["krea-2", "krea2", "krea2-turbo"],
        modality: ModelModality::Image,
        repo: "krea/Krea-2-Turbo",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Krea-2-Turbo 8-step GQA DiT image generator",
    },
    ModelAliasEntry {
        name: "minimax-h3-image",
        aliases: &["h3-image", "minimax-h3-img"],
        modality: ModelModality::Image,
        repo: "Comfy-Org/MiniMax-H3-Image",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "MiniMax H3 Image 6-step PDD 50L DiT + 24L ViT VAE image generator",
    },
    ModelAliasEntry {
        name: "moss-image",
        aliases: &["moss-image-sft", "moss-img"],
        modality: ModelModality::Image,
        repo: "OpenMOSS-Team/MOSS-Image-SFT",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "OpenMOSS MOSS-Image-SFT 42L SiTU DiT image generator",
    },
    ModelAliasEntry {
        name: "sensenova-u1.6",
        aliases: &["sensenova-u1.6-8b-mot", "sensenova-mot"],
        modality: ModelModality::Image,
        repo: "sensenova/SenseNova-U1.6-8B-MoT",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "SenseNova-U1.6-8B-MoT VAE-free pixel-space flow matching image generator",
    },
    ModelAliasEntry {
        name: "ideogram-4.6-dev",
        aliases: &["ideogram-4.6", "ideogram46", "ideogram"],
        modality: ModelModality::Image,
        repo: "ideogram-ai/Ideogram-4.6-dev",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: true,
        description: "Ideogram 4.6 Dev 34L single-stream DiT + Qwen3-VL-8B 13-layer typography & editing generator",
    },
    ModelAliasEntry {
        name: "wan2.2-ti2v-5b",
        aliases: &["wan22-ti2v", "wan2.2", "wan22"],
        modality: ModelModality::Video,
        repo: "Wan-AI/Wan2.2-TI2V-5B",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Wan2.2-TI2V-5B 30L 3D DiT + 48ch 3D VAE T2V/I2V video generator",
    },
    ModelAliasEntry {
        name: "ltx-2.5",
        aliases: &["ltx2.5", "ltx25", "ltx-2.5-distilled"],
        modality: ModelModality::Video,
        repo: "Lightricks/LTX-2.5",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "LTX-2.5 dual-stream 48L Audio+Video DiT generator",
    },
    ModelAliasEntry {
        name: "voxcpm2",
        aliases: &["vox-cpm-2", "voxcpm-2", "openbmb-voxcpm2"],
        modality: ModelModality::Audio,
        repo: "openbmb/VoxCPM2",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "OpenBMB VoxCPM2 2B tokenizer-free 48kHz multilingual TTS & voice cloning (LocDiT + AudioVAE)",
    },
    ModelAliasEntry {
        name: "qwen3-tts",
        aliases: &["qwen3-tts-1.7b", "qwen3-tts-customvoice", "qwen3-tts-12hz"],
        modality: ModelModality::Audio,
        repo: "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Qwen3-TTS 12Hz 1.7B CustomVoice (24kHz 16-RVQ dual-track TTS, 9 voices, 10 languages)",
    },
    ModelAliasEntry {
        name: "qwen3-tts-base",
        aliases: &["qwen3-tts-12hz-base"],
        modality: ModelModality::Audio,
        repo: "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Qwen3-TTS 12Hz 1.7B Base zero-shot voice cloning TTS (24kHz)",
    },
    ModelAliasEntry {
        name: "qwen3-tts-voicedesign",
        aliases: &["qwen3-tts-design"],
        modality: ModelModality::Audio,
        repo: "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Qwen3-TTS 12Hz 1.7B VoiceDesign instruction-steered voice synthesis (24kHz)",
    },
    ModelAliasEntry {
        name: "fish-drama-3",
        aliases: &["drama-3", "fishaudio-drama-3", "drama3"],
        modality: ModelModality::Audio,
        repo: "fishaudio/drama-3",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Fish Audio Drama-3 4B Dual-AR expressive speech & voice cloning TTS (44.1kHz DAC)",
    },
    ModelAliasEntry {
        name: "libra-tts",
        aliases: &["libra", "ekam-libra-tts"],
        modality: ModelModality::Audio,
        repo: "Ekam/Libra-TTS",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Ekam Libra-TTS 307M SVD-compressed 24kHz 16-RVQ TTS (compact 840 MB)",
    },
    ModelAliasEntry {
        name: "kokoro-82m",
        aliases: &["kokoro", "kokoro82m"],
        modality: ModelModality::Audio,
        repo: "hexgrad/Kokoro-82M",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Hexgrad Kokoro-82M ultra-fast 24kHz iSTFTNet TTS (54 voices)",
    },
    ModelAliasEntry {
        name: "omnivoice",
        aliases: &["omni-voice", "k2-omnivoice"],
        modality: ModelModality::Audio,
        repo: "k2-fsa/OmniVoice",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "k2-fsa OmniVoice 600+ language zero-shot NAR diffusion TTS (24kHz Higgs Audio V2)",
    },
    ModelAliasEntry {
        name: "chatterbox",
        aliases: &["chatterbox-tts", "resemble-chatterbox"],
        modality: ModelModality::Audio,
        repo: "ResembleAI/chatterbox",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "ResembleAI Chatterbox 0.5B Llama + S3Gen flow-matching expressive TTS (24kHz)",
    },
    ModelAliasEntry {
        name: "vibevoice-1.5b",
        aliases: &["vibevoice", "vibe-voice"],
        modality: ModelModality::Audio,
        repo: "microsoft/VibeVoice-1.5B",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Microsoft VibeVoice-1.5B multi-speaker 7.5Hz long-form podcast TTS (24kHz)",
    },
    ModelAliasEntry {
        name: "yue2-3b",
        aliases: &["yue2", "yue-2-3b", "yue-2"],
        modality: ModelModality::Audio,
        repo: "m-a-p/YuE2-3B",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "M-A-P YuE2-3B Stage-1/2 lyric-conditioned full-song stereo music generator (44.1kHz)",
    },
    ModelAliasEntry {
        name: "magenta-realtime-3",
        aliases: &["magenta-rt3", "mrt3", "magenta3"],
        modality: ModelModality::Audio,
        repo: "google/magenta-realtime-3",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Google Magenta RealTime 3 streaming 48kHz stereo interactive music generator (SpectroStream + Depthformer)",
    },
    ModelAliasEntry {
        name: "haru-4b",
        aliases: &["haru", "higurashi-haru-4b"],
        modality: ModelModality::Audio,
        repo: "higurashi-ai/Haru-4B",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Higurashi Haru-4B full-duplex 24kHz 7.5Hz voice model (Qwen3.5 Hybrid + ConvNeXt Codec + 1-step MeanFlow)",
    },
    ModelAliasEntry {
        name: "sophon-realtime-v2-29b",
        aliases: &["sophon-realtime", "sophon-rt2", "sophon-29b", "sophon"],
        modality: ModelModality::Audio,
        repo: "adventists-ai/Sophon-Realtime-v2-29B",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Adventists Sophon-Realtime-v2-29B full-duplex speech-to-speech model (DuplexJev Thinker + Qwen3-TTS Talker)",
    },
    ModelAliasEntry {
        name: "realtime1-mini-thinker",
        aliases: &["fish-realtime1-mini", "fish-rt1", "fishaudio-realtime1-mini-thinker"],
        modality: ModelModality::Audio,
        repo: "fishaudio/realtime1-mini-thinker",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Fish Audio Realtime1-Mini-Thinker 35B-A3B full-duplex audio-in reasoning model (16kHz 128-mel + 32L Audio Encoder)",
    },
    ModelAliasEntry {
        name: "laya",
        aliases: &["convai-laya", "laya-decisions"],
        modality: ModelModality::Decision,
        repo: "convaiinnovations/laya",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Convai Laya non-autoregressive calibrated decision engine (ModernBERT + RLCD + conformal abstain/unbound)",
    },
    ModelAliasEntry {
        name: "needle3",
        aliases: &["needle-3", "cactus-needle3"],
        modality: ModelModality::Decision,
        repo: "Cactus-Compute/needle3",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Cactus Compute Needle 3 121M Engram + Hadamard tool-calling, routing & confidence model",
    },
    ModelAliasEntry {
        name: "mirage",
        aliases: &["cactus-mirage", "mirage-vision"],
        modality: ModelModality::Decision,
        repo: "Cactus-Compute/mirage",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Cactus Compute Mirage compact multimodal vision-decision, detection, OCR & extraction model",
    },
    ModelAliasEntry {
        name: "clef-2",
        aliases: &["clef2", "cloudflare-clef-2"],
        modality: ModelModality::Decision,
        repo: "Cloudflare/clef-2",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Cloudflare Clef-2 Qwen4 multimodal joint-schema single-forward-pass decision model",
    },
    ModelAliasEntry {
        name: "kev-4b",
        aliases: &["kev4b", "jaredpalmer-kev-4b"],
        modality: ModelModality::Decision,
        repo: "jaredpalmer/kev-4b",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Kev-4B Qwen3.5-4B calibrated multiple-choice SystemOne LoRA + pointer decision head",
    },
    ModelAliasEntry {
        name: "minimax-music3",
        aliases: &["music3", "minimax-music-3", "minimax-music"],
        modality: ModelModality::Audio,
        repo: "MiniMaxAI/MiniMax-Music3",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "MiniMax Music3 stereo 44.1kHz full-song vocal & instrumental music generator",
    },
    ModelAliasEntry {
        name: "stable-audio-3-medium",
        aliases: &["stable-audio-3", "sa3", "stable-audio"],
        modality: ModelModality::Audio,
        repo: "stabilityai/stable-audio-3-medium",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Stability AI Stable Audio 3 Medium 8-step ping-pong MMDiT 44.1kHz stereo audio & SFX",
    },
    ModelAliasEntry {
        name: "magenta-realtime-2",
        aliases: &["magenta-rt-2", "magenta-rt", "magenta2"],
        modality: ModelModality::Audio,
        repo: "google/magenta-realtime-2",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "Google Magenta Realtime 2 1.2B live 2s chunked 48kHz stereo music + MIDI steering",
    },
    ModelAliasEntry {
        name: "ace-step-1.5",
        aliases: &["acestep-1.5", "acestep", "ace-step"],
        modality: ModelModality::Audio,
        repo: "ACE-Step/acestep-v15-turbo",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "ACE-Step v1.5 Turbo 8-step hybrid LM + DiT stereo 48kHz music generator",
    },
    ModelAliasEntry {
        name: "ace-music-v1-flash",
        aliases: &["ace-music", "ace-music-flash", "acemusic", "acemusic-flash"],
        modality: ModelModality::Audio,
        repo: "ACE-Music/ACE-Music-V1-Flash",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "ACE-Music V1 Flash Looped Qwen3.5 LM + DSpark + Bidirectional DiT + EAR-VAE2 48kHz stereo music generator",
    },
    ModelAliasEntry {
        name: "heartmula-3b",
        aliases: &["heartmula", "heart-mula"],
        modality: ModelModality::Audio,
        repo: "HeartMuLa/HeartMuLa-oss-3B",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "HeartMuLa-oss-3B multilingual dual-AR 8-RVQ 48kHz HeartCodec music generator",
    },
    ModelAliasEntry {
        name: "diffrhythm2",
        aliases: &["diff-rhythm-2", "diffrhythm"],
        modality: ModelModality::Audio,
        repo: "ASLP-lab/DiffRhythm2",
        files: &[],
        primary_file: None,
        companion_repo: None,
        companion_dir: None,
        prefer_q8: false,
        description: "ASLP-lab DiffRhythm2 1.2B non-autoregressive MuQ-MuLan 44.1kHz stereo song generator",
    },
];

pub(crate) struct ResolvedModel {
    pub(crate) path: String,
    pub(crate) modality: ModelModality,
    pub(crate) dflash2: Option<String>,
    pub(crate) prefer_q8: bool,
}

pub(crate) fn models_cache_root() -> PathBuf {
    rad_http::default_models_dir()
}

pub(crate) fn lookup_alias(spec: &str) -> Option<&'static ModelAliasEntry> {
    let key = spec.trim().to_ascii_lowercase();
    for entry in MODEL_REGISTRY {
        if entry.name == key || entry.aliases.iter().any(|&a| a == key) {
            return Some(entry);
        }
    }
    None
}

pub(crate) fn looks_like_model_spec(spec: &str) -> bool {
    let s = spec.trim();
    if s.is_empty() || s.starts_with('-') {
        return false;
    }
    if lookup_alias(s).is_some() {
        return true;
    }
    if s.starts_with("hf://") {
        return true;
    }
    if Path::new(s).exists() {
        return true;
    }
    let clean = s.split(':').next().unwrap_or(s);
    let parts: Vec<&str> = clean.split('/').collect();
    parts.len() == 2
        && !parts[0].is_empty()
        && !parts[1].is_empty()
        && !clean.contains(' ')
        && !clean.starts_with('.')
        && !clean.contains('\\')
}

fn dir_has_weights(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    if dir.join("model_index.json").exists() || dir.join("config.json").exists() {
        return true;
    }
    if let Ok(rd) = std::fs::read_dir(dir) {
        for ent in rd.flatten() {
            let p = ent.path();
            if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
                if matches!(ext, "gguf" | "safetensors") {
                    return true;
                }
            }
        }
    }
    false
}

fn find_existing_local_alias(entry: &ModelAliasEntry) -> Option<PathBuf> {
    let mut dirs = vec![
        models_cache_root().join(entry.name),
        PathBuf::from("./models").join(entry.name),
    ];
    if let Ok(home) = std::env::var("HOME") {
        if !home.is_empty() {
            dirs.push(PathBuf::from(&home).join("models").join(entry.name));
        }
    }
    if let Ok(profile) = std::env::var("USERPROFILE") {
        if !profile.is_empty() {
            dirs.push(PathBuf::from(&profile).join("models").join(entry.name));
        }
    }
    for d in dirs {
        if let Some(pf) = entry.primary_file {
            let fp = d.join(pf);
            if fp.is_file() {
                return Some(fp);
            }
        } else if dir_has_weights(&d) {
            return Some(d);
        }
    }
    None
}

fn find_hf_cli() -> Option<String> {
    for cand in ["hf", "huggingface-cli"] {
        if Command::new(cand).arg("--help").output().map(|o| o.status.success()).unwrap_or(false) {
            return Some(cand.to_string());
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        for rel in [".local/bin/hf", ".local/bin/huggingface-cli"] {
            let p = PathBuf::from(&home).join(rel);
            if p.is_file() {
                return Some(p.to_string_lossy().into_owned());
            }
        }
    }
    None
}

fn curl_download_file(url: &str, dst: &Path) -> Result<()> {
    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut cmd = Command::new("curl");
    cmd.arg("-fL").arg("--retry").arg("3").arg("-C").arg("-");
    if let Ok(tok) = std::env::var("HF_TOKEN").or_else(|_| std::env::var("HUGGING_FACE_HUB_TOKEN")) {
        if !tok.trim().is_empty() {
            cmd.arg("-H").arg(format!("Authorization: Bearer {}", tok.trim()));
        }
    }
    cmd.arg("-o").arg(dst).arg(url);
    let st = cmd.status().with_context(|| format!("failed to run curl for {url}"))?;
    if !st.success() {
        bail!("curl download failed ({st}) for {url}");
    }
    Ok(())
}

fn download_hf_repo_curl(repo: &str, files: &[&str], dst_dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dst_dir)?;
    let target_files: Vec<String> = if !files.is_empty() {
        files.iter().map(|s| s.to_string()).collect()
    } else {
        let api_url = format!("https://huggingface.co/api/models/{repo}");
        let mut cmd = Command::new("curl");
        cmd.arg("-fsSL");
        if let Ok(tok) = std::env::var("HF_TOKEN").or_else(|_| std::env::var("HUGGING_FACE_HUB_TOKEN")) {
            if !tok.trim().is_empty() {
                cmd.arg("-H").arg(format!("Authorization: Bearer {}", tok.trim()));
            }
        }
        cmd.arg(&api_url);
        let out = cmd.output().with_context(|| format!("failed to query HuggingFace API for {repo}"))?;
        if !out.status.success() {
            bail!("HuggingFace API request failed for {repo} (check repo name or set HF_TOKEN)");
        }
        let v: serde_json::Value = serde_json::from_slice(&out.stdout)?;
        let siblings = v
            .get("siblings")
            .and_then(|s| s.as_array())
            .ok_or_else(|| anyhow::anyhow!("unexpected HuggingFace API response for {repo}"))?;
        let mut list = Vec::new();
        for s in siblings {
            if let Some(rf) = s.get("rfilename").and_then(|x| x.as_str()) {
                if rf.starts_with('.') || rf.ends_with(".md") || rf.ends_with(".png") || rf.ends_with(".jpg") || rf.ends_with(".webp") {
                    continue;
                }
                list.push(rf.to_string());
            }
        }
        list
    };
    if target_files.is_empty() {
        bail!("no downloadable files found in {repo}");
    }
    for (idx, rf) in target_files.iter().enumerate() {
        let dst = dst_dir.join(rf);
        if dst.is_file() && std::fs::metadata(&dst).map(|m| m.len() > 0).unwrap_or(false) {
            continue;
        }
        eprintln!("[rad hub] ({}/{}) downloading {repo}/{rf}", idx + 1, target_files.len());
        let url = format!("https://huggingface.co/{repo}/resolve/main/{rf}");
        curl_download_file(&url, &dst)?;
    }
    Ok(())
}

fn download_hf_repo(repo: &str, files: &[&str], dst_dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dst_dir)?;
    eprintln!("[rad hub] fetching https://huggingface.co/{repo} -> {}", dst_dir.display());
    if let Some(cli) = find_hf_cli() {
        let mut cmd = Command::new(&cli);
        cmd.arg("download").arg(repo);
        for f in files {
            cmd.arg(f);
        }
        cmd.arg("--local-dir").arg(dst_dir);
        let st = cmd.status();
        if let Ok(s) = st {
            if s.success() {
                return Ok(());
            }
        }
    }
    download_hf_repo_curl(repo, files, dst_dir)
}

fn detect_dir_modality(dir: &Path, fallback: ModelModality) -> ModelModality {
    if dir.join("dstreamer_config.json").is_file()
        || dir.join("adapter.pt").is_file()
        || dir.join("adapter.safetensors").is_file()
        || dir.join("head.pt").is_file()
        || dir.join("draft_config.json").is_file()
    {
        return ModelModality::Drafter;
    }
    if let Ok(txt) = std::fs::read_to_string(dir.join("model_index.json")) {
        let low = txt.to_ascii_lowercase();
        if low.contains("video") || low.contains("minimaxh3") || low.contains("wan") {
            return ModelModality::Video;
        }
        return ModelModality::Image;
    }
    if dir.join("joint_head.safetensors").is_file()
        || dir.join("mirage.safetensors").is_file()
        || dir.join("checkpoints").join("needle3.safetensors").is_file()
        || dir.join("typed-decisions").is_dir()
    {
        return ModelModality::Decision;
    }
    if dir.join("codec.safetensors").is_file()
        || dir.join("audiovae.pth").is_file()
        || dir.join("codec.pth").is_file()
        || dir.join("speech_tokenizer").is_dir()
    {
        return ModelModality::Audio;
    }
    if let Ok(txt) = std::fs::read_to_string(dir.join("config.json")) {
        let low = txt.to_ascii_lowercase();
        if low.contains("qwen3_tts")
            || low.contains("voxcpm")
            || low.contains("dual_ar")
            || low.contains("omnivoice")
            || low.contains("vibevoice")
            || low.contains("istftnet")
            || low.contains("talker_config")
            || low.contains("stable_audio")
            || low.contains("acestep")
            || low.contains("heartmula")
            || low.contains("diffrhythm")
            || low.contains("magenta")
            || low.contains("yue2")
            || low.contains("music3")
        {
            return ModelModality::Audio;
        }
    }
    if dir.join("transformer").is_dir() && dir.join("vae").is_dir() {
        return ModelModality::Image;
    }
    fallback
}

pub(crate) fn resolve_or_download(spec: &str, expected: Option<ModelModality>) -> Result<ResolvedModel> {
    let trimmed = spec.trim();
    if Path::new(trimmed).exists() {
        let p = Path::new(trimmed);
        let modality = if let Some(m) = expected {
            m
        } else if p.is_dir() {
            detect_dir_modality(p, ModelModality::Llm)
        } else {
            ModelModality::Llm
        };
        return Ok(ResolvedModel {
            path: trimmed.to_string(),
            modality,
            dflash2: None,
            prefer_q8: false,
        });
    }

    if let Some(entry) = lookup_alias(trimmed) {
        if let Some(existing) = find_existing_local_alias(entry) {
            let dflash2 = entry.companion_dir.and_then(|cd| {
                let base = if existing.is_dir() { existing.clone() } else { existing.parent()?.to_path_buf() };
                let p = base.join(cd).join("model.safetensors");
                if p.exists() { Some(p.to_string_lossy().into_owned()) } else { None }
            });
            return Ok(ResolvedModel {
                path: existing.to_string_lossy().into_owned(),
                modality: entry.modality,
                dflash2,
                prefer_q8: entry.prefer_q8,
            });
        }
        let dst_dir = if entry.repo.eq_ignore_ascii_case("apple/dStreamer") {
            models_cache_root().join("dstreamer")
        } else if entry.modality == ModelModality::Drafter {
            models_cache_root().join("drafters").join(entry.name)
        } else {
            models_cache_root().join(entry.name)
        };
        download_hf_repo(entry.repo, entry.files, &dst_dir)?;
        let mut dflash2 = None;
        if let (Some(crepo), Some(cdir)) = (entry.companion_repo, entry.companion_dir) {
            let cdst = dst_dir.join(cdir);
            if !cdst.join("model.safetensors").exists() {
                let _ = download_hf_repo(crepo, &[], &cdst);
            }
            if cdst.join("model.safetensors").exists() {
                dflash2 = Some(cdst.join("model.safetensors").to_string_lossy().into_owned());
            }
        }
        let final_path = if let Some(pf) = entry.primary_file {
            dst_dir.join(pf)
        } else {
            dst_dir
        };
        return Ok(ResolvedModel {
            path: final_path.to_string_lossy().into_owned(),
            modality: entry.modality,
            dflash2,
            prefer_q8: entry.prefer_q8,
        });
    }

    let cleaned = trimmed.strip_prefix("hf://").unwrap_or(trimmed);
    let (repo, file_opt) = if let Some((r, f)) = cleaned.split_once(':') {
        (r, Some(f))
    } else {
        (cleaned, None)
    };
    let segs: Vec<&str> = repo.split('/').collect();
    if segs.len() == 2 && !segs[0].is_empty() && !segs[1].is_empty() {
        let slug = format!("{}--{}", segs[0], segs[1]);
        let dst_dir = models_cache_root().join(slug);
        if let Some(f) = file_opt {
            let fp = dst_dir.join(f);
            if !fp.is_file() {
                download_hf_repo(repo, &[f], &dst_dir)?;
            }
            let modality = expected.unwrap_or_else(|| {
                let low = f.to_ascii_lowercase();
                if low.contains("flux") || low.contains("z-image") || low.contains("qwen-image") {
                    ModelModality::Image
                } else if low.contains("minimax-h3") {
                    ModelModality::Video
                } else {
                    ModelModality::Llm
                }
            });
            return Ok(ResolvedModel {
                path: fp.to_string_lossy().into_owned(),
                modality,
                dflash2: None,
                prefer_q8: false,
            });
        }
        if !dir_has_weights(&dst_dir) {
            download_hf_repo(repo, &[], &dst_dir)?;
        }
        let modality = expected.unwrap_or_else(|| detect_dir_modality(&dst_dir, ModelModality::Llm));
        let low = repo.to_ascii_lowercase();
        let prefer_q8 = low.contains("z-image") || low.contains("qwen-image-2.1");
        return Ok(ResolvedModel {
            path: dst_dir.to_string_lossy().into_owned(),
            modality,
            dflash2: None,
            prefer_q8,
        });
    }

    bail!("model path or alias not found: {trimmed} (run `rad list` to see built-in aliases or pass `org/repo`)")
}

pub(crate) fn run_pull_cmd(args: &[String]) -> Result<()> {
    let spec = args
        .first()
        .ok_or_else(|| anyhow::anyhow!("usage: rad pull <alias | org/repo[:file]>"))?;
    let res = resolve_or_download(spec, None)?;
    println!("Ready [{}]: {}", res.modality.as_str(), res.path);
    if let Some(ref d) = res.dflash2 {
        println!("Companion DFlash2: {d}");
    }
    Ok(())
}

pub(crate) fn is_uncensored_entry(entry: &ModelAliasEntry) -> bool {
    let hay = format!(
        "{} {} {} {}",
        entry.name,
        entry.repo,
        entry.description,
        entry.aliases.join(" ")
    )
    .to_ascii_lowercase();
    hay.contains("uncensored")
        || hay.contains("abliterat")
        || hay.contains("heretic")
        || hay.contains("dealignai")
}

pub(crate) fn run_list_cmd(args: &[String]) -> Result<()> {
    let root = models_cache_root();
    let filter = args.first().map(|s| s.trim().to_ascii_lowercase());
    println!("RAD Model Aliases (cache: {})", root.display());
    println!();
    println!("{:<38} {:<7} {:<10} {:<56} {}", "ALIAS", "TYPE", "STATUS", "HUGGINGFACE REPO", "DESCRIPTION");
    for entry in MODEL_REGISTRY {
        if let Some(ref flt) = filter {
            if flt == "uncensored" || flt == "abliterated" || flt == "heretic" {
                if !is_uncensored_entry(entry) {
                    continue;
                }
            } else if entry.modality.as_str() != flt.as_str()
                && !entry.name.to_ascii_lowercase().contains(flt.as_str())
                && !entry.repo.to_ascii_lowercase().contains(flt.as_str())
            {
                continue;
            }
        }
        let status = if find_existing_local_alias(entry).is_some() { "cached" } else { "remote" };
        println!(
            "{:<38} {:<7} {:<10} {:<56} {}",
            entry.name,
            entry.modality.as_str(),
            status,
            entry.repo,
            entry.description
        );
    }
    println!();
    println!("Examples:");
    println!("  rad list uncensored");
    println!("  rad pull swift-qwen4-35b-uncensored");
    println!("  rad pull qwen4-35b-uncensored");
    println!("  rad pull deepseek-v4.1-flash-uncensored-janght3");
    println!("  rad serve luceqwen4-35b-fast");
    println!("  rad serve z-image-turbo");
    Ok(())
}
