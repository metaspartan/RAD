pub mod dinov3;
pub mod direct3d_v3;
pub mod gpu_util;
pub mod marching_cubes;
pub mod marching_cubes_lut;
pub mod mesh_export;
pub mod trellis2;

use std::path::{Path, PathBuf};
use anyhow::{bail, Result};
use rad_hip::HipStream;
use crate::gpu_util::create_stream;

use crate::direct3d_v3::{run_direct3d_v3, voxelize_mesh_to_patches, Direct3DV3Config};
use crate::mesh_export::Mesh3D;
use crate::trellis2::{run_trellis2, Trellis2GenConfig, Trellis2Paths};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mesh3DArch {
    Trellis2,
    Direct3DV3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mesh3DFormat {
    Glb,
    Obj,
}

impl Mesh3DFormat {
    pub fn from_ext(path: &str) -> Self {
        if path.to_ascii_lowercase().ends_with(".obj") {
            Self::Obj
        } else {
            Self::Glb
        }
    }

    pub fn content_type(&self) -> &'static str {
        match self {
            Self::Glb => "model/gltf-binary",
            Self::Obj => "text/plain; charset=utf-8",
        }
    }
}

pub struct Mesh3DGenRequest {
    pub image_bytes: Vec<u8>,
    pub resolution: usize,
    pub steps: Option<usize>,
    pub guidance: Option<f32>,
    pub seed: u64,
    pub generate_texture: bool,
    pub format: Mesh3DFormat,
    pub render_preview_png: bool,
}

pub struct Mesh3DGenResult {
    pub bytes: Vec<u8>,
    pub preview_png: Option<Vec<u8>>,
    pub format: Mesh3DFormat,
    pub arch: Mesh3DArch,
    pub vertices: usize,
    pub faces: usize,
    pub elapsed_secs: f64,
}

pub struct Mesh3DPipeline {
    pub arch: Mesh3DArch,
    pub model_dir: PathBuf,
    pub dino_path: PathBuf,
    pub shape_vae_path: Option<PathBuf>,
    pub tex_vae_path: Option<PathBuf>,
    pub coarse_trellis: Option<Trellis2Paths>,
    pub prefer_q4: bool,
    stream: HipStream,
}

unsafe impl Send for Mesh3DPipeline {}

impl Drop for Mesh3DPipeline {
    fn drop(&mut self) {
        if !self.stream.is_null() {
            unsafe {
                let _ = rad_hip::hipStreamSynchronize(self.stream);
            }
            self.stream = std::ptr::null_mut();
        }
    }
}

impl Mesh3DPipeline {
    pub fn load(
        model_path: &Path,
        dino_override: Option<&Path>,
        vae_override: Option<&Path>,
        prefer_q4: bool,
    ) -> Result<Self> {
        let stream = create_stream()?;
        let base = if model_path.is_dir() {
            model_path.to_path_buf()
        } else {
            model_path.parent().unwrap_or(Path::new(".")).to_path_buf()
        };
        let is_d3d = base.join("shape_transformers_512").is_dir()
            || base.join("model_index.json").is_file()
                && std::fs::read_to_string(base.join("model_index.json"))
                    .map(|s| s.contains("Direct3DV3"))
                    .unwrap_or(false)
            || model_path
                .file_name()
                .and_then(|s| s.to_str())
                .map(|s| s.contains("shape_transformers"))
                .unwrap_or(false);

        if is_d3d {
            let stage_dir = if base.join("shape_transformers_512").is_dir() {
                base.join("shape_transformers_512")
            } else {
                base.clone()
            };
            let dino_path = if let Some(dp) = dino_override {
                dp.to_path_buf()
            } else {
                let cands = [
                    base.join("dinov3-vith16plus/model.safetensors"),
                    base.parent().unwrap_or(&base).join("dinov3-vith16plus/model.safetensors"),
                    base.join("dino_v3_vit_h.safetensors"),
                ];
                cands
                    .into_iter()
                    .find(|p| p.is_file())
                    .ok_or_else(|| anyhow::anyhow!("Direct3D-V3 requires DINOv3-ViT-H+ weights (pass --mesh3d-dino)"))?
            };
            let trellis_dir = base.parent().unwrap_or(&base).join("trellis2");
            let coarse_trellis = if trellis_dir.join("trellis_2_bf16.safetensors").is_file()
                && trellis_dir.join("trellis_2_shape_vae_bf16.safetensors").is_file()
                && trellis_dir.join("dino_v3_vit_l.safetensors").is_file()
            {
                Some(Trellis2Paths {
                    dino_path: trellis_dir.join("dino_v3_vit_l.safetensors"),
                    dit_path: trellis_dir.join("trellis_2_bf16.safetensors"),
                    shape_vae_path: trellis_dir.join("trellis_2_shape_vae_bf16.safetensors"),
                    tex_vae_path: None,
                })
            } else {
                None
            };
            return Ok(Self {
                arch: Mesh3DArch::Direct3DV3,
                model_dir: stage_dir,
                dino_path,
                shape_vae_path: None,
                tex_vae_path: None,
                coarse_trellis,
                prefer_q4,
                stream,
            });
        }

        let dit_path = if model_path.is_file() {
            model_path.to_path_buf()
        } else {
            let cands = [
                base.join("trellis_2_bf16.safetensors"),
                base.join("diffusion_models/trellis_2_bf16.safetensors"),
                base.join("trellis_2_int8_convrot.safetensors"),
                base.join("diffusion_models/trellis_2_int8_convrot.safetensors"),
                base.join("ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors"),
            ];
            cands
                .into_iter()
                .find(|p| p.is_file())
                .ok_or_else(|| anyhow::anyhow!("TRELLIS.2 DiT safetensors not found in {}", base.display()))?
        };
        let dino_path = if let Some(dp) = dino_override {
            dp.to_path_buf()
        } else {
            let cands = [
                base.join("dino_v3_vit_l.safetensors"),
                base.join("clip_vision/dino_v3_vit_l.safetensors"),
                base.parent().unwrap_or(&base).join("dino_v3_vit_l.safetensors"),
            ];
            cands
                .into_iter()
                .find(|p| p.is_file())
                .ok_or_else(|| anyhow::anyhow!("TRELLIS.2 requires dino_v3_vit_l.safetensors (pass --mesh3d-dino)"))?
        };
        let shape_vae_path = if let Some(vp) = vae_override {
            vp.to_path_buf()
        } else {
            let cands = [
                base.join("trellis_2_shape_vae_bf16.safetensors"),
                base.join("vae/trellis_2_shape_vae_bf16.safetensors"),
                base.join("ckpts/shape_dec_next_dc_f16c32_fp16.safetensors"),
            ];
            cands
                .into_iter()
                .find(|p| p.is_file())
                .ok_or_else(|| anyhow::anyhow!("TRELLIS.2 requires trellis_2_shape_vae_bf16.safetensors"))?
        };
        let tex_vae_path = [
            base.join("trellis_2_texture_vae_bf16.safetensors"),
            base.join("vae/trellis_2_texture_vae_bf16.safetensors"),
            base.join("ckpts/tex_dec_next_dc_f16c32_fp16.safetensors"),
        ]
        .into_iter()
        .find(|p| p.is_file());

        Ok(Self {
            arch: Mesh3DArch::Trellis2,
            model_dir: dit_path,
            dino_path,
            shape_vae_path: Some(shape_vae_path),
            tex_vae_path,
            coarse_trellis: None,
            prefer_q4,
            stream,
        })
    }

    pub fn generate(&self, req: &Mesh3DGenRequest) -> Result<Mesh3DGenResult> {
        if req.image_bytes.is_empty() {
            bail!("3D generation requires an input reference image");
        }
        let t0 = std::time::Instant::now();
        let mesh: Mesh3D = match self.arch {
            Mesh3DArch::Trellis2 => {
                let paths = Trellis2Paths {
                    dino_path: self.dino_path.clone(),
                    dit_path: self.model_dir.clone(),
                    shape_vae_path: self.shape_vae_path.clone().unwrap(),
                    tex_vae_path: self.tex_vae_path.clone(),
                };
                let steps = req.steps.unwrap_or(12);
                let cfg = Trellis2GenConfig {
                    resolution: req.resolution.max(512),
                    ss_steps: steps,
                    shape_steps: steps,
                    tex_steps: steps,
                    guidance: req.guidance.unwrap_or(7.5),
                    seed: req.seed,
                    generate_texture: req.generate_texture,
                    prefer_q4: self.prefer_q4,
                };
                run_trellis2(self.stream, &paths, &req.image_bytes, &cfg)?
            }
            Mesh3DArch::Direct3DV3 => {
                let coarse_patches = if let Some(ref tp) = self.coarse_trellis {
                    let c_cfg = Trellis2GenConfig {
                        resolution: 512,
                        ss_steps: 10,
                        shape_steps: 10,
                        tex_steps: 0,
                        guidance: 7.5,
                        seed: req.seed,
                        generate_texture: false,
                        prefer_q4: self.prefer_q4,
                    };
                    let coarse_mesh = run_trellis2(self.stream, tp, &req.image_bytes, &c_cfg)?;
                    let patches = voxelize_mesh_to_patches(&coarse_mesh, 512, 8, 0);
                    eprintln!("[rad-3d] Direct3D-V3 coarse shell: {} active 64^3 patches", patches.len());
                    patches
                } else {
                    Vec::new()
                };
                let cfg = Direct3DV3Config {
                    steps: req.steps.unwrap_or(15),
                    guidance: req.guidance.unwrap_or(4.0),
                    seed: req.seed,
                    prefer_q4: self.prefer_q4,
                };
                run_direct3d_v3(self.stream, &self.model_dir, &self.dino_path, &req.image_bytes, coarse_patches, &cfg)?
            }
        };
        let vertices = mesh.vertices.len();
        let faces = mesh.faces.len();
        let bytes = match req.format {
            Mesh3DFormat::Glb => mesh.to_glb_bytes()?,
            Mesh3DFormat::Obj => mesh.to_obj_bytes(),
        };
        let preview_png = if req.render_preview_png {
            mesh.render_turntable_png(384).ok()
        } else {
            None
        };
        Ok(Mesh3DGenResult {
            bytes,
            preview_png,
            format: req.format,
            arch: self.arch,
            vertices,
            faces,
            elapsed_secs: t0.elapsed().as_secs_f64(),
        })
    }
}
