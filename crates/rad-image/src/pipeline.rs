use anyhow::Result;
use base64::Engine as _;
use image::{ImageBuffer, ImageFormat as ImgFmt, Rgb};
use rad_core::arch::ops_ext;
use rad_core::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, upload_f32, WeightSource};
use rad_hip::DevBuf;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::time::Instant;
use crate::config::{Flux3Config, FluxArch};
use crate::dit::Flux3DiT;
use crate::ideogram46::Ideogram46DiT;
use crate::krea2::Krea2DiT;
use crate::minimax_h3_img::{MiniMaxH3ImageDiT, MiniMaxH3ImageVae};
use crate::moss::MossImageDiT;
use crate::qwen21::Qwen21DiT;
use crate::qwen21_vae::Qwen21Vae;
use crate::scheduler::{
    build_4d_rope_tables, make_flux2_cond_ids, make_image_ids, make_qwen21_img_ids,
    make_qwen21_txt_ids, make_text_ids, make_zimage_cap_ids, make_zimage_img_ids,
    FlowMatchEulerScheduler, SplitMixRng,
};
use crate::sensenova_mot::SenseNovaMotDiT;
use crate::text_enc::{load_tokenizer_any, Flux3TextEncoder};
use crate::vae::Flux2Vae;
use crate::zimage::ZImageDiT;
use tokenizers::Tokenizer;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFormat {
    Png,
    Jpeg,
    Webp,
}

impl ImageFormat {
    pub fn from_str_opt(s: Option<&str>) -> Self {
        match s.unwrap_or("png").to_ascii_lowercase().as_str() {
            "jpeg" | "jpg" => Self::Jpeg,
            "webp" => Self::Webp,
            _ => Self::Png,
        }
    }

    pub fn content_type(&self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Jpeg => "image/jpeg",
            Self::Webp => "image/webp",
        }
    }

    pub fn ext(&self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Jpeg => "jpg",
            Self::Webp => "webp",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ImageGenRequest {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub width: usize,
    pub height: usize,
    pub steps: Option<usize>,
    pub guidance_scale: Option<f32>,
    pub seed: Option<u64>,
    pub format: ImageFormat,
    pub reference_images: Vec<Vec<u8>>,
    pub mask_image: Option<Vec<u8>>,
}

pub struct ImageGenResult {
    pub encoded: Vec<u8>,
    pub width: usize,
    pub height: usize,
    pub seed: u64,
    pub format: ImageFormat,
    pub text_ms: f64,
    pub denoise_ms: f64,
    pub vae_ms: f64,
    pub total_ms: f64,
}

struct RopeCacheEntry {
    key: (usize, usize, usize),
    d_tc: DevBuf,
    d_ts: DevBuf,
    d_ic: DevBuf,
    d_is: DevBuf,
    d_jc: DevBuf,
    d_js: DevBuf,
}

pub enum DiTModel {
    Flux(Flux3DiT),
    ZImage(ZImageDiT),
    Qwen21(Qwen21DiT),
    Krea2(Krea2DiT),
    MiniMaxH3Image(MiniMaxH3ImageDiT),
    MossImage(MossImageDiT),
    SenseNovaMot(SenseNovaMotDiT),
    Ideogram46(Ideogram46DiT),
}

impl DiTModel {
    pub fn cfg(&self) -> &Flux3Config {
        match self {
            Self::Flux(m) => &m.cfg,
            Self::ZImage(m) => &m.cfg,
            Self::Qwen21(m) => &m.cfg,
            Self::Krea2(m) => &m.cfg,
            Self::MiniMaxH3Image(m) => &m.cfg,
            Self::MossImage(m) => &m.cfg,
            Self::SenseNovaMot(m) => &m.cfg,
            Self::Ideogram46(m) => &m.cfg,
        }
    }

    pub fn stream(&self) -> rad_hip::HipStream {
        match self {
            Self::Flux(m) => m.stream(),
            Self::ZImage(m) => m.stream(),
            Self::Qwen21(m) => m.stream(),
            Self::Krea2(m) => m.stream(),
            Self::MiniMaxH3Image(m) => m.stream(),
            Self::MossImage(m) => m.stream(),
            Self::SenseNovaMot(m) => m.stream(),
            Self::Ideogram46(m) => m.stream(),
        }
    }

    pub fn reset_txt_cache(&mut self) {
        match self {
            Self::Flux(m) => m.reset_txt_cache(),
            Self::ZImage(m) => m.reset_txt_cache(),
            Self::Qwen21(m) => m.reset_txt_cache(),
            Self::Krea2(m) => m.reset_txt_cache(),
            Self::MiniMaxH3Image(m) => m.reset_txt_cache(),
            Self::MossImage(m) => m.reset_txt_cache(),
            Self::SenseNovaMot(m) => m.reset_txt_cache(),
            Self::Ideogram46(m) => m.reset_txt_cache(),
        }
    }
}

pub enum VaeModel {
    Flux(Flux2Vae),
    Qwen21(Qwen21Vae),
    MiniMaxH3Image(MiniMaxH3ImageVae),
    PixelSpace,
}

impl VaeModel {
    pub fn decode_to_rgb(&self, d_latents_seq: &DevBuf, lat_h: usize, lat_w: usize) -> Result<(Vec<u8>, usize, usize)> {
        match self {
            Self::Flux(v) => v.decode_to_rgb(d_latents_seq, lat_h, lat_w),
            Self::Qwen21(v) => v.decode_to_rgb(d_latents_seq, lat_h, lat_w),
            Self::MiniMaxH3Image(v) => v.decode_to_rgb(d_latents_seq, lat_h, lat_w),
            Self::PixelSpace => anyhow::bail!("PixelSpace model decodes RGB directly"),
        }
    }
}

pub struct Flux3Pipeline {
    pub dit: DiTModel,
    pub vae: VaeModel,
    pub text_enc: Option<Flux3TextEncoder>,
    pub raw_tokenizer: Option<Tokenizer>,
    te_path: PathBuf,
    tok_path: PathBuf,
    prefer_q4: bool,
    prompt_cache: Vec<(String, Vec<f32>, usize)>,
    rope_cache: Option<RopeCacheEntry>,
    lat_cap: usize,
    d_latents: Option<DevBuf>,
    d_pred: Option<DevBuf>,
}

fn load_noise_f32(arch: FluxArch, lat_h: usize, lat_w: usize, in_ch: usize, seed: u64) -> Result<Vec<f32>> {
    let img_len = lat_h * lat_w;
    let lat_elems = img_len * in_ch;
    if let Ok(path) = std::env::var("RAD_FLUX_NOISE_FILE") {
        if !path.is_empty() {
            let bytes = std::fs::read(&path)?;
            if bytes.len() != lat_elems * 4 {
                anyhow::bail!("RAD_FLUX_NOISE_FILE size mismatch: got {} bytes, expected {}", bytes.len(), lat_elems * 4);
            }
            let mut raw = vec![0.0f32; lat_elems];
            for (i, ch) in bytes.chunks_exact(4).enumerate() {
                raw[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            }
            return match arch {
                FluxArch::ZImage => {
                    let c = in_ch / 4;
                    let h = lat_h * 2;
                    let w = lat_w * 2;
                    let hw = h * w;
                    let mut packed = vec![0.0f32; lat_elems];
                    for py in 0..lat_h {
                        for px in 0..lat_w {
                            let dst = &mut packed[(py * lat_w + px) * in_ch..(py * lat_w + px + 1) * in_ch];
                            for dy in 0..2 {
                                for dx in 0..2 {
                                    let sp = (py * 2 + dy) * w + (px * 2 + dx);
                                    let base = (dy * 2 + dx) * c;
                                    for ch in 0..c {
                                        dst[base + ch] = raw[ch * hw + sp];
                                    }
                                }
                            }
                        }
                    }
                    Ok(packed)
                }
                FluxArch::QwenImage21 => {
                    let mut packed = vec![0.0f32; lat_elems];
                    for sp in 0..img_len {
                        for ch in 0..in_ch {
                            packed[sp * in_ch + ch] = raw[ch * img_len + sp];
                        }
                    }
                    Ok(packed)
                }
                _ => Ok(raw),
            };
        }
    }
    let mut rng = SplitMixRng::new(seed);
    let mut noise = vec![0.0f32; lat_elems];
    rng.fill_randn(&mut noise);
    Ok(noise)
}

impl Flux3Pipeline {
    pub fn load(
        dit_path: &Path,
        vae_path: &Path,
        text_encoder_path: &Path,
        tokenizer_path: &Path,
        prefer_q4: bool,
    ) -> Result<Self> {
        Self::load_with_lora(dit_path, vae_path, text_encoder_path, tokenizer_path, prefer_q4, None)
    }

    pub fn load_with_lora(
        dit_path: &Path,
        vae_path: &Path,
        text_encoder_path: &Path,
        tokenizer_path: &Path,
        prefer_q4: bool,
        lora_spec: Option<&str>,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let arch = {
            let src = WeightSource::open(dit_path)?;
            Flux3Config::from_source(&src)?.arch
        };
        let mut init_free_b: usize = 0;
        let mut init_tot_b: usize = 0;
        let has_init_mem = unsafe { rad_hip::hipMemGetInfo(&mut init_free_b, &mut init_tot_b) } == rad_hip::HIP_SUCCESS;
        let is_large_dit = matches!(arch, FluxArch::QwenImage21 | FluxArch::Ideogram46)
            || (arch == FluxArch::Flux2 && {
                WeightSource::open(dit_path)
                    .ok()
                    .and_then(|s| Flux3Config::from_source(&s).ok())
                    .map(|c| c.joint_attention_dim >= 15360)
                    .unwrap_or(false)
            });
        let dit_q4 = if has_init_mem && init_tot_b <= 16 * 1024 * 1024 * 1024 {
            true
        } else if is_large_dit && has_init_mem && init_tot_b <= 36 * 1024 * 1024 * 1024 {
            true
        } else if is_large_dit {
            prefer_q4
        } else {
            false
        };
        let dit = match arch {
            FluxArch::ZImage => DiTModel::ZImage(ZImageDiT::load_with_lora(dit_path, dit_q4, lora_spec)?),
            FluxArch::QwenImage21 => DiTModel::Qwen21(Qwen21DiT::load_with_lora(dit_path, dit_q4, lora_spec)?),
            FluxArch::Krea2 => DiTModel::Krea2(Krea2DiT::load(dit_path, dit_q4, lora_spec)?),
            FluxArch::MiniMaxH3Image => DiTModel::MiniMaxH3Image(MiniMaxH3ImageDiT::load(dit_path, dit_q4, lora_spec)?),
            FluxArch::MossImage => DiTModel::MossImage(MossImageDiT::load(dit_path, dit_q4, lora_spec)?),
            FluxArch::SenseNovaMot => DiTModel::SenseNovaMot(SenseNovaMotDiT::load(dit_path, dit_q4, lora_spec)?),
            FluxArch::Ideogram46 => DiTModel::Ideogram46(Ideogram46DiT::load(dit_path, dit_q4, lora_spec)?),
            FluxArch::Flux2 | FluxArch::Flux3 => DiTModel::Flux(Flux3DiT::load_with_lora(dit_path, dit_q4, lora_spec)?),
        };
        let vae = match arch {
            FluxArch::QwenImage21 | FluxArch::Krea2 => VaeModel::Qwen21(Qwen21Vae::load(vae_path)?),
            FluxArch::MiniMaxH3Image => VaeModel::MiniMaxH3Image(MiniMaxH3ImageVae::load(vae_path)?),
            FluxArch::SenseNovaMot => VaeModel::PixelSpace,
            _ => VaeModel::Flux(Flux2Vae::load(vae_path)?),
        };
        let cfg = dit.cfg().clone();
        let mut free_b: usize = 0;
        let mut tot_b: usize = 0;
        let has_mem_info = unsafe { rad_hip::hipMemGetInfo(&mut free_b, &mut tot_b) } == rad_hip::HIP_SUCCESS;
        let force_offload = std::env::var("RAD_FLUX_OFFLOAD_TE").map(|v| v == "1").unwrap_or(false);
        let offload_te = cfg.arch == FluxArch::SenseNovaMot
            || force_offload
            || (has_mem_info && match cfg.arch {
                FluxArch::Flux2 if cfg.joint_attention_dim >= 15360 => free_b < 18 * 1024 * 1024 * 1024,
                FluxArch::QwenImage21 | FluxArch::Krea2 | FluxArch::MiniMaxH3Image | FluxArch::Ideogram46 => free_b < 14 * 1024 * 1024 * 1024,
                FluxArch::ZImage | FluxArch::MossImage => free_b < 8 * 1024 * 1024 * 1024,
                _ => false,
            });
        let raw_tokenizer = if cfg.arch == FluxArch::SenseNovaMot {
            Some(load_tokenizer_any(tokenizer_path, dit_path)?)
        } else {
            None
        };
        let text_enc = if offload_te {
            None
        } else {
            Some(Flux3TextEncoder::load(
                text_encoder_path,
                tokenizer_path,
                cfg.pad_multiple,
                cfg.text_out_layers.clone(),
                cfg.prompt_template,
                cfg.unpadded_text,
                prefer_q4,
            )?)
        };
        eprintln!(
            "rad-image {:?} pipeline ready in {:.2}s (flow_map={}, guidance_embed={}, offload_te={}, steps={}, q4={}, lora={})",
            cfg.arch,
            t0.elapsed().as_secs_f64(),
            cfg.flow_map,
            cfg.has_guidance_embed,
            offload_te,
            cfg.default_steps,
            prefer_q4,
            lora_spec.unwrap_or("none")
        );
        Ok(Self {
            dit,
            vae,
            text_enc,
            raw_tokenizer,
            te_path: text_encoder_path.to_path_buf(),
            tok_path: tokenizer_path.to_path_buf(),
            prefer_q4,
            prompt_cache: Vec::new(),
            rope_cache: None,
            lat_cap: 0,
            d_latents: None,
            d_pred: None,
        })
    }

    fn encode_prompt_pair(&mut self, pos: &str, neg: &str) -> Result<((Vec<f32>, usize), (Vec<f32>, usize))> {
        if self.text_enc.is_some() {
            let a = self.encode_prompt(pos)?;
            let b = self.encode_prompt(neg)?;
            return Ok((a, b));
        }
        let cached_a = self.prompt_cache.iter().find(|(k, _, _)| k == pos).map(|(_, v, l)| (v.clone(), *l));
        let cached_b = self.prompt_cache.iter().find(|(k, _, _)| k == neg).map(|(_, v, l)| (v.clone(), *l));
        if let (Some(a), Some(b)) = (cached_a.clone(), cached_b.clone()) {
            return Ok((a, b));
        }
        let cfg = self.dit.cfg().clone();
        let mut te = Flux3TextEncoder::load(
            &self.te_path,
            &self.tok_path,
            cfg.pad_multiple,
            cfg.text_out_layers.clone(),
            cfg.prompt_template,
            cfg.unpadded_text,
            self.prefer_q4,
        )?;
        let a = match cached_a {
            Some(v) => v,
            None => {
                let r = te.encode(pos)?;
                if self.prompt_cache.len() >= 8 { self.prompt_cache.remove(0); }
                self.prompt_cache.push((pos.to_string(), r.0.clone(), r.1));
                r
            }
        };
        let b = match cached_b {
            Some(v) => v,
            None => {
                let r = te.encode(neg)?;
                if self.prompt_cache.len() >= 8 { self.prompt_cache.remove(0); }
                self.prompt_cache.push((neg.to_string(), r.0.clone(), r.1));
                r
            }
        };
        drop(te);
        Ok((a, b))
    }

    fn encode_prompt(&mut self, prompt: &str) -> Result<(Vec<f32>, usize)> {
        if let Some(ref mut te) = self.text_enc {
            return te.encode(prompt);
        }
        if let Some(pos) = self.prompt_cache.iter().position(|(k, _, _)| k == prompt) {
            let entry = self.prompt_cache.remove(pos);
            let out = (entry.1.clone(), entry.2);
            self.prompt_cache.push(entry);
            return Ok(out);
        }
        let cfg = self.dit.cfg().clone();
        let mut te = Flux3TextEncoder::load(
            &self.te_path,
            &self.tok_path,
            cfg.pad_multiple,
            cfg.text_out_layers.clone(),
            cfg.prompt_template,
            cfg.unpadded_text,
            self.prefer_q4,
        )?;
        let res = te.encode(prompt)?;
        drop(te);
        if self.prompt_cache.len() >= 8 {
            self.prompt_cache.remove(0);
        }
        self.prompt_cache.push((prompt.to_string(), res.0.clone(), res.1));
        Ok(res)
    }

    fn ensure_latents(&mut self, lat_elems: usize) -> Result<()> {
        if lat_elems > self.lat_cap || self.d_latents.is_none() || self.d_pred.is_none() {
            self.d_latents = None;
            self.d_pred = None;
            self.d_latents = Some(dev_alloc(lat_elems * 4)?);
            self.d_pred = Some(dev_alloc(lat_elems * 4)?);
            self.lat_cap = lat_elems;
        }
        Ok(())
    }

    fn maybe_dump_latents(d_latents: &DevBuf, lat_elems: usize) -> Result<()> {
        if let Ok(path) = std::env::var("RAD_FLUX_DUMP_LATENTS") {
            if !path.is_empty() {
                let mut host = vec![0u8; lat_elems * 4];
                dev_copy_to_host(d_latents, &mut host)?;
                std::fs::write(&path, &host)?;
            }
        }
        Ok(())
    }

    fn generate_zimage(&mut self, req: &ImageGenRequest) -> Result<ImageGenResult> {
        let t_all = Instant::now();
        let cfg = self.dit.cfg().clone();
        let width = ((req.width.max(64) + 15) / 16) * 16;
        let height = ((req.height.max(64) + 15) / 16) * 16;
        let lat_w = width / 16;
        let lat_h = height / 16;
        let img_len = lat_h * lat_w;
        let in_ch = cfg.in_channels;
        let steps = req.steps.unwrap_or(cfg.default_steps).max(1);
        let guidance = req.guidance_scale.unwrap_or(cfg.default_guidance);
        let seed = req.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos() as u64
        });

        let t_te = Instant::now();
        let (cap_embeds, cap_ori_len) = self.encode_prompt(&req.prompt)?;
        let d_cap = upload_f32(&cap_embeds)?;
        let use_cfg = guidance > 1.0 + 1e-4;
        let neg_pack = if use_cfg {
            let neg_p = req.negative_prompt.as_deref().unwrap_or("");
            let (ne, nl) = self.encode_prompt(neg_p)?;
            Some((upload_f32(&ne)?, nl))
        } else {
            None
        };
        let text_ms = t_te.elapsed().as_secs_f64() * 1000.0;

        let cap_pad_len = ((cap_ori_len + 31) / 32) * 32;
        let img_pad_len = ((img_len + 31) / 32) * 32;
        let rope_key = (lat_h, lat_w, cap_pad_len);
        if self.rope_cache.as_ref().map(|c| c.key != rope_key).unwrap_or(true) {
            let cap_ids = make_zimage_cap_ids(cap_pad_len);
            let img_ids = make_zimage_img_ids(lat_h, lat_w, cap_pad_len, img_pad_len);
            let mut uni_ids = Vec::with_capacity(img_pad_len + cap_pad_len);
            uni_ids.extend_from_slice(&img_ids);
            uni_ids.extend_from_slice(&cap_ids);
            let (cc, cs) = build_4d_rope_tables(&cap_ids, cfg.axes_dims_rope, cfg.rope_theta);
            let (ic, is) = build_4d_rope_tables(&img_ids, cfg.axes_dims_rope, cfg.rope_theta);
            let (uc, us) = build_4d_rope_tables(&uni_ids, cfg.axes_dims_rope, cfg.rope_theta);
            self.rope_cache = Some(RopeCacheEntry {
                key: rope_key,
                d_tc: upload_f32(&cc)?,
                d_ts: upload_f32(&cs)?,
                d_ic: upload_f32(&ic)?,
                d_is: upload_f32(&is)?,
                d_jc: upload_f32(&uc)?,
                d_js: upload_f32(&us)?,
            });
        }
        let neg_rope = if let Some((_, nl)) = &neg_pack {
            let ncap_pad = ((*nl + 31) / 32) * 32;
            let ncap_ids = make_zimage_cap_ids(ncap_pad);
            let nimg_ids = make_zimage_img_ids(lat_h, lat_w, ncap_pad, img_pad_len);
            let mut nuni_ids = Vec::with_capacity(img_pad_len + ncap_pad);
            nuni_ids.extend_from_slice(&nimg_ids);
            nuni_ids.extend_from_slice(&ncap_ids);
            let (cc, cs) = build_4d_rope_tables(&ncap_ids, cfg.axes_dims_rope, cfg.rope_theta);
            let (ic, is) = build_4d_rope_tables(&nimg_ids, cfg.axes_dims_rope, cfg.rope_theta);
            let (uc, us) = build_4d_rope_tables(&nuni_ids, cfg.axes_dims_rope, cfg.rope_theta);
            Some((
                upload_f32(&cc)?, upload_f32(&cs)?,
                upload_f32(&ic)?, upload_f32(&is)?,
                upload_f32(&uc)?, upload_f32(&us)?,
            ))
        } else {
            None
        };

        let lat_elems = img_len * in_ch;
        let noise = load_noise_f32(FluxArch::ZImage, lat_h, lat_w, in_ch, seed)?;
        self.ensure_latents(lat_elems)?;
        let stream = self.dit.stream();
        let noise_bytes = unsafe { std::slice::from_raw_parts(noise.as_ptr() as *const u8, lat_elems * 4) };
        dev_copy_from(self.d_latents.as_mut().unwrap(), noise_bytes, Some(stream))?;
        let mut d_uncond = if use_cfg { Some(dev_alloc(lat_elems * 4)?) } else { None };

        let sched = FlowMatchEulerScheduler::new(cfg.shift, steps);
        self.dit.reset_txt_cache();
        let t_den = Instant::now();
        let rope_ref = self.rope_cache.as_ref().unwrap();
        let d_latents = self.d_latents.as_mut().unwrap();
        let d_pred = self.d_pred.as_mut().unwrap();
        let DiTModel::ZImage(ref mut zdit) = self.dit else { unreachable!() };
        for i in 0..steps {
            let (sigma, _, dt) = sched.step_info(i);
            zdit.forward(
                d_latents, img_len,
                &d_cap, cap_ori_len,
                sigma,
                &rope_ref.d_tc, &rope_ref.d_ts,
                &rope_ref.d_ic, &rope_ref.d_is,
                &rope_ref.d_jc, &rope_ref.d_js,
                d_pred,
            )?;
            if use_cfg {
                if let (Some((ref d_ncap, nl)), Some((ref ncc, ref ncs, ref nic, ref nis, ref nuc, ref nus)), Some(ref mut d_u)) =
                    (&neg_pack, &neg_rope, &mut d_uncond)
                {
                    zdit.forward(
                        d_latents, img_len,
                        d_ncap, *nl,
                        sigma,
                        ncc, ncs, nic, nis, nuc, nus,
                        d_u,
                    )?;
                    unsafe {
                        ops_ext::rad_flux_euler_step(stream, d_latents.ptr as *mut f32, d_u.ptr as *const f32, -dt * (1.0 - guidance), lat_elems as i32);
                        ops_ext::rad_flux_euler_step(stream, d_latents.ptr as *mut f32, d_pred.ptr as *const f32, -dt * guidance, lat_elems as i32);
                    }
                }
            } else {
                unsafe {
                    ops_ext::rad_flux_euler_step(stream, d_latents.ptr as *mut f32, d_pred.ptr as *const f32, -dt, lat_elems as i32);
                }
            }
        }
        unsafe { rad_hip::hipStreamSynchronize(stream) };
        let denoise_ms = t_den.elapsed().as_secs_f64() * 1000.0;
        Self::maybe_dump_latents(d_latents, lat_elems)?;

        let t_vae = Instant::now();
        let (mut rgb, out_w, out_h) = self.vae.decode_to_rgb(d_latents, lat_h, lat_w)?;
        if let (Some(ref mask_bytes), Some(ref base_bytes)) = (&req.mask_image, req.reference_images.first()) {
            apply_mask_composite_rgb(&mut rgb, out_w, out_h, base_bytes, mask_bytes)?;
        }
        let encoded = encode_rgb(&rgb, out_w, out_h, req.format)?;
        let vae_ms = t_vae.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_all.elapsed().as_secs_f64() * 1000.0;

        Ok(ImageGenResult { encoded, width: out_w, height: out_h, seed, format: req.format, text_ms, denoise_ms, vae_ms, total_ms })
    }

    fn generate_qwen21(&mut self, req: &ImageGenRequest) -> Result<ImageGenResult> {
        let t_all = Instant::now();
        let cfg = self.dit.cfg().clone();
        let width = ((req.width.max(64) + 31) / 32) * 32;
        let height = ((req.height.max(64) + 31) / 32) * 32;
        let lat_w = width / 16;
        let lat_h = height / 16;
        let img_len = lat_h * lat_w;
        let in_ch = cfg.in_channels;
        let steps = req.steps.unwrap_or(cfg.default_steps).max(1);
        let guidance = req.guidance_scale.unwrap_or(cfg.default_guidance);
        let seed = req.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos() as u64
        });

        let t_te = Instant::now();
        let use_cfg = guidance > 1.0 + 1e-4;
        let (txt_embeds, txt_len, neg_opt) = if let Ok(pe_path) = std::env::var("RAD_FLUX_PE_FILE") {
            if !pe_path.is_empty() {
                let bytes = std::fs::read(&pe_path)?;
                let n = bytes.len() / 4;
                let mut vals = vec![0.0f32; n];
                for (i, ch) in bytes.chunks_exact(4).enumerate() {
                    vals[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                }
                let seq = n / cfg.joint_attention_dim;
                let neg = if use_cfg { Some(self.encode_prompt(req.negative_prompt.as_deref().unwrap_or(""))?) } else { None };
                (vals, seq, neg)
            } else if use_cfg {
                let (a, b) = self.encode_prompt_pair(&req.prompt, req.negative_prompt.as_deref().unwrap_or(""))?;
                (a.0, a.1, Some(b))
            } else {
                let a = self.encode_prompt(&req.prompt)?;
                (a.0, a.1, None)
            }
        } else if use_cfg {
            let (a, b) = self.encode_prompt_pair(&req.prompt, req.negative_prompt.as_deref().unwrap_or(""))?;
            (a.0, a.1, Some(b))
        } else {
            let a = self.encode_prompt(&req.prompt)?;
            (a.0, a.1, None)
        };
        if let Ok(dump_pe) = std::env::var("RAD_FLUX_DUMP_PE") {
            if !dump_pe.is_empty() {
                let raw = unsafe { std::slice::from_raw_parts(txt_embeds.as_ptr() as *const u8, txt_embeds.len() * 4) };
                let _ = std::fs::write(&dump_pe, raw);
            }
        }
        let d_txt = upload_f32(&txt_embeds)?;
        let neg_pack = match neg_opt {
            Some((ne, nl)) => Some((upload_f32(&ne)?, nl)),
            None => None,
        };
        let text_ms = t_te.elapsed().as_secs_f64() * 1000.0;

        let rope_key = (lat_h, lat_w, txt_len);
        if self.rope_cache.as_ref().map(|c| c.key != rope_key).unwrap_or(true) {
            let txt_ids = make_qwen21_txt_ids(txt_len);
            let img_ids = make_qwen21_img_ids(txt_len, lat_h, lat_w);
            let (tc, ts) = build_4d_rope_tables(&txt_ids, cfg.axes_dims_rope, cfg.rope_theta);
            let (ic, is) = build_4d_rope_tables(&img_ids, cfg.axes_dims_rope, cfg.rope_theta);
            self.rope_cache = Some(RopeCacheEntry {
                key: rope_key,
                d_tc: upload_f32(&tc)?,
                d_ts: upload_f32(&ts)?,
                d_ic: upload_f32(&ic)?,
                d_is: upload_f32(&is)?,
                d_jc: dev_alloc(16)?,
                d_js: dev_alloc(16)?,
            });
        }
        let neg_rope = if let Some((_, nl)) = &neg_pack {
            let ntxt_ids = make_qwen21_txt_ids(*nl);
            let nimg_ids = make_qwen21_img_ids(*nl, lat_h, lat_w);
            let (tc, ts) = build_4d_rope_tables(&ntxt_ids, cfg.axes_dims_rope, cfg.rope_theta);
            let (ic, is) = build_4d_rope_tables(&nimg_ids, cfg.axes_dims_rope, cfg.rope_theta);
            Some((upload_f32(&tc)?, upload_f32(&ts)?, upload_f32(&ic)?, upload_f32(&is)?))
        } else {
            None
        };

        let lat_elems = img_len * in_ch;
        let noise = load_noise_f32(FluxArch::QwenImage21, lat_h, lat_w, in_ch, seed)?;
        self.ensure_latents(lat_elems)?;
        let stream = self.dit.stream();
        let noise_bytes = unsafe { std::slice::from_raw_parts(noise.as_ptr() as *const u8, lat_elems * 4) };
        dev_copy_from(self.d_latents.as_mut().unwrap(), noise_bytes, Some(stream))?;
        let mut d_uncond = if use_cfg { Some(dev_alloc(lat_elems * 4)?) } else { None };

        let sched = if let Some(ref sigs) = cfg.sample_sigmas {
            if req.steps.is_none() || steps == sigs.len() {
                FlowMatchEulerScheduler::from_sigmas(sigs)
            } else {
                FlowMatchEulerScheduler::new_qwen21(img_len, steps)
            }
        } else {
            FlowMatchEulerScheduler::new_qwen21(img_len, steps)
        };
        let actual_steps = sched.sigmas.len().saturating_sub(1);
        self.dit.reset_txt_cache();
        let t_den = Instant::now();
        let rope_ref = self.rope_cache.as_ref().unwrap();
        let d_latents = self.d_latents.as_mut().unwrap();
        let d_pred = self.d_pred.as_mut().unwrap();
        let DiTModel::Qwen21(ref mut qdit) = self.dit else { unreachable!() };
        for i in 0..actual_steps {
            let (sigma, _, dt) = sched.step_info(i);
            qdit.forward(
                d_latents, img_len,
                &d_txt, txt_len,
                sigma,
                &rope_ref.d_tc, &rope_ref.d_ts,
                &rope_ref.d_ic, &rope_ref.d_is,
                d_pred,
            )?;
            if use_cfg {
                if let (Some((ref d_ntxt, nl)), Some((ref ntc, ref nts, ref nic, ref nis)), Some(ref mut d_u)) =
                    (&neg_pack, &neg_rope, &mut d_uncond)
                {
                    qdit.forward(
                        d_latents, img_len,
                        d_ntxt, *nl,
                        sigma,
                        ntc, nts, nic, nis,
                        d_u,
                    )?;
                    unsafe {
                        ops_ext::rad_flux_euler_step(stream, d_latents.ptr as *mut f32, d_u.ptr as *const f32, dt * (1.0 - guidance), lat_elems as i32);
                        ops_ext::rad_flux_euler_step(stream, d_latents.ptr as *mut f32, d_pred.ptr as *const f32, dt * guidance, lat_elems as i32);
                    }
                }
            } else {
                unsafe {
                    ops_ext::rad_flux_euler_step(stream, d_latents.ptr as *mut f32, d_pred.ptr as *const f32, dt, lat_elems as i32);
                }
            }
        }
        unsafe { rad_hip::hipStreamSynchronize(stream) };
        let denoise_ms = t_den.elapsed().as_secs_f64() * 1000.0;
        Self::maybe_dump_latents(d_latents, lat_elems)?;

        let t_vae = Instant::now();
        let (mut rgb, out_w, out_h) = self.vae.decode_to_rgb(d_latents, lat_h, lat_w)?;
        if let (Some(ref mask_bytes), Some(ref base_bytes)) = (&req.mask_image, req.reference_images.first()) {
            apply_mask_composite_rgb(&mut rgb, out_w, out_h, base_bytes, mask_bytes)?;
        }
        let encoded = encode_rgb(&rgb, out_w, out_h, req.format)?;
        let vae_ms = t_vae.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_all.elapsed().as_secs_f64() * 1000.0;

        Ok(ImageGenResult { encoded, width: out_w, height: out_h, seed, format: req.format, text_ms, denoise_ms, vae_ms, total_ms })
    }

    fn generate_krea2(&mut self, req: &ImageGenRequest) -> Result<ImageGenResult> {
        let t_all = Instant::now();
        let cfg = self.dit.cfg().clone();
        let width = ((req.width.max(64) + 15) / 16) * 16;
        let height = ((req.height.max(64) + 15) / 16) * 16;
        let lat_w = width / 8;
        let lat_h = height / 8;
        let img_len = lat_h * lat_w;
        let in_ch = cfg.in_channels;
        let steps = req.steps.unwrap_or(cfg.default_steps).max(1);
        let guidance = req.guidance_scale.unwrap_or(cfg.default_guidance);
        let seed = req.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos() as u64
        });
        let t_te = Instant::now();
        let (txt_embeds, txt_len) = self.encode_prompt(&req.prompt)?;
        let d_txt = upload_f32(&txt_embeds)?;
        let use_cfg = guidance > 1.0 + 1e-4;
        let neg_pack = if use_cfg {
            let neg_p = req.negative_prompt.as_deref().unwrap_or("");
            let (ne, nl) = self.encode_prompt(neg_p)?;
            Some((upload_f32(&ne)?, nl))
        } else {
            None
        };
        let text_ms = t_te.elapsed().as_secs_f64() * 1000.0;

        let mut joint_ids = make_qwen21_txt_ids(txt_len);
        joint_ids.extend_from_slice(&make_qwen21_img_ids(txt_len, lat_h, lat_w));
        let (jc, js) = build_4d_rope_tables(&joint_ids, cfg.axes_dims_rope, cfg.rope_theta);
        let d_jc = upload_f32(&jc)?;
        let d_js = upload_f32(&js)?;
        let neg_rope = if let Some((_, nl)) = &neg_pack {
            let mut nids = make_qwen21_txt_ids(*nl);
            nids.extend_from_slice(&make_qwen21_img_ids(*nl, lat_h, lat_w));
            let (njc, njs) = build_4d_rope_tables(&nids, cfg.axes_dims_rope, cfg.rope_theta);
            Some((upload_f32(&njc)?, upload_f32(&njs)?))
        } else {
            None
        };

        let lat_elems = img_len * in_ch;
        let noise = load_noise_f32(FluxArch::Krea2, lat_h, lat_w, in_ch, seed)?;
        self.ensure_latents(lat_elems)?;
        let stream = self.dit.stream();
        let noise_bytes = unsafe { std::slice::from_raw_parts(noise.as_ptr() as *const u8, lat_elems * 4) };
        dev_copy_from(self.d_latents.as_mut().unwrap(), noise_bytes, Some(stream))?;
        let mut d_uncond = if use_cfg { Some(dev_alloc(lat_elems * 4)?) } else { None };
        let sched = FlowMatchEulerScheduler::new(cfg.shift, steps);
        self.dit.reset_txt_cache();
        let t_den = Instant::now();
        let d_latents = self.d_latents.as_mut().unwrap();
        let d_pred = self.d_pred.as_mut().unwrap();
        let DiTModel::Krea2(ref mut kdit) = self.dit else { unreachable!() };
        for i in 0..steps {
            let (sigma, _, dt) = sched.step_info(i);
            kdit.forward(d_latents, img_len, &d_txt, txt_len, sigma, &d_jc, &d_js, d_pred)?;
            if use_cfg {
                if let (Some((ref d_ntxt, nl)), Some((ref njc, ref njs)), Some(ref mut d_u)) = (&neg_pack, &neg_rope, &mut d_uncond) {
                    kdit.forward(d_latents, img_len, d_ntxt, *nl, sigma, njc, njs, d_u)?;
                    unsafe {
                        ops_ext::rad_flux_euler_step(stream, d_latents.ptr as *mut f32, d_u.ptr as *const f32, dt * (1.0 - guidance), lat_elems as i32);
                        ops_ext::rad_flux_euler_step(stream, d_latents.ptr as *mut f32, d_pred.ptr as *const f32, dt * guidance, lat_elems as i32);
                    }
                }
            } else {
                unsafe {
                    ops_ext::rad_flux_euler_step(stream, d_latents.ptr as *mut f32, d_pred.ptr as *const f32, dt, lat_elems as i32);
                }
            }
        }
        unsafe { rad_hip::hipStreamSynchronize(stream) };
        let denoise_ms = t_den.elapsed().as_secs_f64() * 1000.0;
        let t_vae = Instant::now();
        let (mut rgb, out_w, out_h) = self.vae.decode_to_rgb(d_latents, lat_h, lat_w)?;
        if let (Some(ref mask_bytes), Some(ref base_bytes)) = (&req.mask_image, req.reference_images.first()) {
            apply_mask_composite_rgb(&mut rgb, out_w, out_h, base_bytes, mask_bytes)?;
        }
        let encoded = encode_rgb(&rgb, out_w, out_h, req.format)?;
        let vae_ms = t_vae.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_all.elapsed().as_secs_f64() * 1000.0;
        Ok(ImageGenResult { encoded, width: out_w, height: out_h, seed, format: req.format, text_ms, denoise_ms, vae_ms, total_ms })
    }

    fn generate_minimax_h3_img(&mut self, req: &ImageGenRequest) -> Result<ImageGenResult> {
        let t_all = Instant::now();
        let cfg = self.dit.cfg().clone();
        let width = ((req.width.max(64) + 15) / 16) * 16;
        let height = ((req.height.max(64) + 15) / 16) * 16;
        let lat_w = width / 16;
        let lat_h = height / 16;
        let img_len = lat_h * lat_w;
        let in_ch = cfg.in_channels;
        let steps = req.steps.unwrap_or(cfg.default_steps).max(1);
        let seed = req.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos() as u64
        });
        let t_te = Instant::now();
        let (txt_embeds, txt_len) = self.encode_prompt(&req.prompt)?;
        let d_txt = upload_f32(&txt_embeds)?;
        let text_ms = t_te.elapsed().as_secs_f64() * 1000.0;

        let mut joint_ids = make_qwen21_txt_ids(txt_len);
        joint_ids.extend_from_slice(&make_qwen21_img_ids(txt_len, lat_h, lat_w));
        let (jc, js) = build_4d_rope_tables(&joint_ids, cfg.axes_dims_rope, cfg.rope_theta);
        let d_jc = upload_f32(&jc)?;
        let d_js = upload_f32(&js)?;

        let lat_elems = img_len * in_ch;
        let noise = load_noise_f32(FluxArch::MiniMaxH3Image, lat_h, lat_w, in_ch, seed)?;
        self.ensure_latents(lat_elems)?;
        let stream = self.dit.stream();
        let noise_bytes = unsafe { std::slice::from_raw_parts(noise.as_ptr() as *const u8, lat_elems * 4) };
        dev_copy_from(self.d_latents.as_mut().unwrap(), noise_bytes, Some(stream))?;

        let sched = if let Some(ref sigs) = cfg.sample_sigmas {
            if req.steps.is_none() || steps == sigs.len().saturating_sub(1) {
                FlowMatchEulerScheduler::from_sigmas(sigs)
            } else {
                FlowMatchEulerScheduler::new(cfg.shift, steps)
            }
        } else {
            FlowMatchEulerScheduler::new(cfg.shift, steps)
        };
        let actual_steps = sched.sigmas.len().saturating_sub(1);
        self.dit.reset_txt_cache();
        let t_den = Instant::now();
        let d_latents = self.d_latents.as_mut().unwrap();
        let d_pred = self.d_pred.as_mut().unwrap();
        let DiTModel::MiniMaxH3Image(ref mut h3dit) = self.dit else { unreachable!() };
        for i in 0..actual_steps {
            let (sigma, _, dt) = sched.step_info(i);
            h3dit.forward(d_latents, img_len, &d_txt, txt_len, sigma, i, &d_jc, &d_js, d_pred)?;
            unsafe {
                ops_ext::rad_flux_euler_step(stream, d_latents.ptr as *mut f32, d_pred.ptr as *const f32, dt, lat_elems as i32);
            }
        }
        unsafe { rad_hip::hipStreamSynchronize(stream) };
        let denoise_ms = t_den.elapsed().as_secs_f64() * 1000.0;
        let t_vae = Instant::now();
        let (mut rgb, out_w, out_h) = self.vae.decode_to_rgb(d_latents, lat_h, lat_w)?;
        if let (Some(ref mask_bytes), Some(ref base_bytes)) = (&req.mask_image, req.reference_images.first()) {
            apply_mask_composite_rgb(&mut rgb, out_w, out_h, base_bytes, mask_bytes)?;
        }
        let encoded = encode_rgb(&rgb, out_w, out_h, req.format)?;
        let vae_ms = t_vae.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_all.elapsed().as_secs_f64() * 1000.0;
        Ok(ImageGenResult { encoded, width: out_w, height: out_h, seed, format: req.format, text_ms, denoise_ms, vae_ms, total_ms })
    }

    fn generate_moss(&mut self, req: &ImageGenRequest) -> Result<ImageGenResult> {
        let t_all = Instant::now();
        let cfg = self.dit.cfg().clone();
        let width = ((req.width.max(64) + 15) / 16) * 16;
        let height = ((req.height.max(64) + 15) / 16) * 16;
        let lat_w = width / 16;
        let lat_h = height / 16;
        let img_len = lat_h * lat_w;
        let in_ch = cfg.in_channels;
        let steps = req.steps.unwrap_or(cfg.default_steps).max(1);
        let guidance = req.guidance_scale.unwrap_or(cfg.default_guidance);
        let seed = req.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos() as u64
        });
        let t_te = Instant::now();
        let (txt_embeds, txt_len) = self.encode_prompt(&req.prompt)?;
        let d_txt = upload_f32(&txt_embeds)?;
        let use_cfg = guidance > 1.0 + 1e-4;
        let neg_pack = if use_cfg {
            let neg_p = req.negative_prompt.as_deref().unwrap_or("");
            let (ne, nl) = self.encode_prompt(neg_p)?;
            Some((upload_f32(&ne)?, nl))
        } else {
            None
        };
        let text_ms = t_te.elapsed().as_secs_f64() * 1000.0;

        let txt_ids = make_qwen21_txt_ids(txt_len);
        let img_ids = make_qwen21_img_ids(txt_len, lat_h, lat_w);
        let mut joint_ids = Vec::with_capacity(img_len + txt_len);
        joint_ids.extend_from_slice(&img_ids);
        joint_ids.extend_from_slice(&txt_ids);
        let (tc, ts) = build_4d_rope_tables(&txt_ids, cfg.axes_dims_rope, cfg.rope_theta);
        let (jc, js) = build_4d_rope_tables(&joint_ids, cfg.axes_dims_rope, cfg.rope_theta);
        let (d_tc, d_ts, d_jc, d_js) = (upload_f32(&tc)?, upload_f32(&ts)?, upload_f32(&jc)?, upload_f32(&js)?);
        let neg_rope = if let Some((_, nl)) = &neg_pack {
            let ntids = make_qwen21_txt_ids(*nl);
            let niids = make_qwen21_img_ids(*nl, lat_h, lat_w);
            let mut njids = Vec::with_capacity(img_len + *nl);
            njids.extend_from_slice(&niids);
            njids.extend_from_slice(&ntids);
            let (ntc, nts) = build_4d_rope_tables(&ntids, cfg.axes_dims_rope, cfg.rope_theta);
            let (njc, njs) = build_4d_rope_tables(&njids, cfg.axes_dims_rope, cfg.rope_theta);
            Some((upload_f32(&ntc)?, upload_f32(&nts)?, upload_f32(&njc)?, upload_f32(&njs)?))
        } else {
            None
        };

        let lat_elems = img_len * in_ch;
        let noise = load_noise_f32(FluxArch::MossImage, lat_h, lat_w, in_ch, seed)?;
        self.ensure_latents(lat_elems)?;
        let stream = self.dit.stream();
        let noise_bytes = unsafe { std::slice::from_raw_parts(noise.as_ptr() as *const u8, lat_elems * 4) };
        dev_copy_from(self.d_latents.as_mut().unwrap(), noise_bytes, Some(stream))?;
        let mut d_uncond = if use_cfg { Some(dev_alloc(lat_elems * 4)?) } else { None };
        let sched = FlowMatchEulerScheduler::new(cfg.shift, steps);
        self.dit.reset_txt_cache();
        let t_den = Instant::now();
        let d_latents = self.d_latents.as_mut().unwrap();
        let d_pred = self.d_pred.as_mut().unwrap();
        let DiTModel::MossImage(ref mut mdit) = self.dit else { unreachable!() };
        for i in 0..steps {
            let (sigma, _, dt) = sched.step_info(i);
            mdit.forward(d_latents, img_len, &d_txt, txt_len, sigma, &d_tc, &d_ts, &d_jc, &d_js, d_pred, false)?;
            if use_cfg {
                if let (Some((ref d_ntxt, nl)), Some((ref ntc, ref nts, ref njc, ref njs)), Some(ref mut d_u)) = (&neg_pack, &neg_rope, &mut d_uncond) {
                    mdit.forward(d_latents, img_len, d_ntxt, *nl, sigma, ntc, nts, njc, njs, d_u, true)?;
                    unsafe {
                        ops_ext::rad_flux_euler_step(stream, d_latents.ptr as *mut f32, d_u.ptr as *const f32, dt * (1.0 - guidance), lat_elems as i32);
                        ops_ext::rad_flux_euler_step(stream, d_latents.ptr as *mut f32, d_pred.ptr as *const f32, dt * guidance, lat_elems as i32);
                    }
                }
            } else {
                unsafe {
                    ops_ext::rad_flux_euler_step(stream, d_latents.ptr as *mut f32, d_pred.ptr as *const f32, dt, lat_elems as i32);
                }
            }
        }
        unsafe { rad_hip::hipStreamSynchronize(stream) };
        let denoise_ms = t_den.elapsed().as_secs_f64() * 1000.0;
        let t_vae = Instant::now();
        let (mut rgb, out_w, out_h) = self.vae.decode_to_rgb(d_latents, lat_h, lat_w)?;
        if let (Some(ref mask_bytes), Some(ref base_bytes)) = (&req.mask_image, req.reference_images.first()) {
            apply_mask_composite_rgb(&mut rgb, out_w, out_h, base_bytes, mask_bytes)?;
        }
        let encoded = encode_rgb(&rgb, out_w, out_h, req.format)?;
        let vae_ms = t_vae.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_all.elapsed().as_secs_f64() * 1000.0;
        Ok(ImageGenResult { encoded, width: out_w, height: out_h, seed, format: req.format, text_ms, denoise_ms, vae_ms, total_ms })
    }

    fn generate_sensenova_mot(&mut self, req: &ImageGenRequest) -> Result<ImageGenResult> {
        let t_all = Instant::now();
        let cfg = self.dit.cfg().clone();
        let width = ((req.width.max(64) + 31) / 32) * 32;
        let height = ((req.height.max(64) + 31) / 32) * 32;
        let th = height / 32;
        let tw = width / 32;
        let steps = req.steps.unwrap_or(cfg.default_steps).max(1);
        let guidance = req.guidance_scale.unwrap_or(cfg.default_guidance);
        let seed = req.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos() as u64
        });
        let t_te = Instant::now();
        let tok = self.raw_tokenizer.as_ref().ok_or_else(|| anyhow::anyhow!("SenseNova tokenizer not loaded"))?;
        let formatted = format!("<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n", req.prompt);
        let enc = tok.encode(formatted, false).map_err(|e| anyhow::anyhow!("sensenova encode: {e}"))?;
        let pos_ids: Vec<i32> = enc.get_ids().iter().map(|&x| x as i32).collect();
        let txt_len = pos_ids.len().max(1);
        let txt_rope_ids = make_qwen21_txt_ids(txt_len);
        let img_rope_ids = make_qwen21_img_ids(txt_len, th, tw);
        let (tc, ts) = build_4d_rope_tables(&txt_rope_ids, cfg.axes_dims_rope, cfg.rope_theta);
        let (ic, is) = build_4d_rope_tables(&img_rope_ids, cfg.axes_dims_rope, cfg.rope_theta);
        let (d_tc, d_ts, d_ic, d_is) = (upload_f32(&tc)?, upload_f32(&ts)?, upload_f32(&ic)?, upload_f32(&is)?);
        let use_cfg = guidance > 1.0 + 1e-4;
        let neg_ids = if use_cfg {
            let nf = format!("<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n", req.negative_prompt.as_deref().unwrap_or(""));
            let ne = tok.encode(nf, false).map_err(|e| anyhow::anyhow!("sensenova neg encode: {e}"))?;
            let ids: Vec<i32> = ne.get_ids().iter().map(|&x| x as i32).collect();
            let nl = ids.len().max(1);
            let nt_ids = make_qwen21_txt_ids(nl);
            let ni_ids = make_qwen21_img_ids(nl, th, tw);
            let (ntc, nts) = build_4d_rope_tables(&nt_ids, cfg.axes_dims_rope, cfg.rope_theta);
            let (nic, nis) = build_4d_rope_tables(&ni_ids, cfg.axes_dims_rope, cfg.rope_theta);
            Some((ids, nl, upload_f32(&ntc)?, upload_f32(&nts)?, upload_f32(&nic)?, upload_f32(&nis)?))
        } else {
            None
        };
        let text_ms = t_te.elapsed().as_secs_f64() * 1000.0;

        let pix_elems = 3 * height * width;
        let mut rng = SplitMixRng::new(seed);
        let mut noise = vec![0.0f32; pix_elems];
        rng.fill_randn(&mut noise);
        self.ensure_latents(pix_elems)?;
        let stream = self.dit.stream();
        let noise_bytes = unsafe { std::slice::from_raw_parts(noise.as_ptr() as *const u8, pix_elems * 4) };
        dev_copy_from(self.d_latents.as_mut().unwrap(), noise_bytes, Some(stream))?;
        let mut d_uncond = if use_cfg { Some(dev_alloc(pix_elems * 4)?) } else { None };
        let sched = FlowMatchEulerScheduler::new(cfg.shift, steps);
        self.dit.reset_txt_cache();
        let t_den = Instant::now();
        let d_latents = self.d_latents.as_mut().unwrap();
        let d_pred = self.d_pred.as_mut().unwrap();
        let DiTModel::SenseNovaMot(ref mut sdit) = self.dit else { unreachable!() };
        if !use_cfg {
            sdit.prefill_prompt_tokens(&pos_ids, &d_tc, &d_ts)?;
        }
        for i in 0..steps {
            let (sigma, _, dt) = sched.step_info(i);
            if use_cfg {
                sdit.prefill_prompt_tokens(&pos_ids, &d_tc, &d_ts)?;
            }
            sdit.forward_pixel_step(d_latents, height, width, txt_len, sigma, &d_ic, &d_is, d_pred)?;
            if use_cfg {
                if let (Some((ref nids, nl, ref ntc, ref nts, ref nic, ref nis)), Some(ref mut d_u)) = (&neg_ids, &mut d_uncond) {
                    sdit.prefill_prompt_tokens(nids, ntc, nts)?;
                    sdit.forward_pixel_step(d_latents, height, width, *nl, sigma, nic, nis, d_u)?;
                    unsafe {
                        ops_ext::rad_flux_euler_step(stream, d_latents.ptr as *mut f32, d_u.ptr as *const f32, dt * (1.0 - guidance), pix_elems as i32);
                        ops_ext::rad_flux_euler_step(stream, d_latents.ptr as *mut f32, d_pred.ptr as *const f32, dt * guidance, pix_elems as i32);
                    }
                }
            } else {
                unsafe {
                    ops_ext::rad_flux_euler_step(stream, d_latents.ptr as *mut f32, d_pred.ptr as *const f32, dt, pix_elems as i32);
                }
            }
        }
        unsafe { rad_hip::hipStreamSynchronize(stream) };
        let denoise_ms = t_den.elapsed().as_secs_f64() * 1000.0;
        let t_vae = Instant::now();
        let mut chw = vec![0.0f32; pix_elems];
        dev_copy_to_host(d_latents, unsafe { std::slice::from_raw_parts_mut(chw.as_mut_ptr() as *mut u8, pix_elems * 4) })?;
        let hw = height * width;
        let mut rgb = vec![0u8; pix_elems];
        for p in 0..hw {
            for c in 0..3 {
                let v = ((chw[c * hw + p] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                rgb[p * 3 + c] = v;
            }
        }
        if let (Some(ref mask_bytes), Some(ref base_bytes)) = (&req.mask_image, req.reference_images.first()) {
            apply_mask_composite_rgb(&mut rgb, width, height, base_bytes, mask_bytes)?;
        }
        let encoded = encode_rgb(&rgb, width, height, req.format)?;
        let vae_ms = t_vae.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_all.elapsed().as_secs_f64() * 1000.0;
        Ok(ImageGenResult { encoded, width, height, seed, format: req.format, text_ms, denoise_ms, vae_ms, total_ms })
    }

    fn ensure_no_unsupported_refs(&self, req: &ImageGenRequest) -> Result<()> {
        if !req.reference_images.is_empty() && req.mask_image.is_none() {
            anyhow::bail!(
                "{:?} does not support unmasked reference_images; use a Flux reference-conditioned model or provide mask_image",
                self.dit.cfg().arch
            );
        }
        Ok(())
    }

    fn generate_ideogram46(&mut self, req: &ImageGenRequest) -> Result<ImageGenResult> {
        let t_all = Instant::now();
        let cfg = self.dit.cfg().clone();
        let width = ((req.width.max(64) + 15) / 16) * 16;
        let height = ((req.height.max(64) + 15) / 16) * 16;
        let lat_w = width / 16;
        let lat_h = height / 16;
        let img_len = lat_h * lat_w;
        let in_ch = cfg.in_channels;
        let steps = req.steps.unwrap_or(cfg.default_steps).max(1);
        let seed = req.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos() as u64
        });
        let t_te = Instant::now();
        let (txt_embeds, txt_len) = self.encode_prompt(&req.prompt)?;
        let d_txt = upload_f32(&txt_embeds)?;
        let text_ms = t_te.elapsed().as_secs_f64() * 1000.0;

        let mut ref_tokens_all: Vec<f32> = Vec::new();
        let mut ref_ids_all: Vec<[f32; 4]> = Vec::new();
        if let VaeModel::Flux(ref fvae) = self.vae {
            for (idx, img_bytes) in req.reference_images.iter().enumerate() {
                let dyn_img = image::load_from_memory(img_bytes)?;
                let rw = ((dyn_img.width() as usize).clamp(64, 4096) / 16) * 16;
                let rh = ((dyn_img.height() as usize).clamp(64, 4096) / 16) * 16;
                let rgb = dyn_img
                    .resize_exact(rw as u32, rh as u32, image::imageops::FilterType::Lanczos3)
                    .to_rgb8();
                let (d_c, clh, clw) = fvae.encode_rgb_to_tokens(rgb.as_raw(), rw, rh)?;
                let mut host_c = vec![0.0f32; clh * clw * in_ch];
                let raw = unsafe { std::slice::from_raw_parts_mut(host_c.as_mut_ptr() as *mut u8, host_c.len() * 4) };
                dev_copy_to_host(&d_c, raw)?;
                ref_tokens_all.extend_from_slice(&host_c);
                ref_ids_all.extend_from_slice(&make_flux2_cond_ids(clh, clw, 10.0 * (1 + idx) as f32));
            }
        }
        let ref_len = ref_ids_all.len();
        let d_ref_opt = if ref_len > 0 { Some(upload_f32(&ref_tokens_all)?) } else { None };
        let txt_ids = make_text_ids(txt_len);
        let img_ids = make_image_ids(lat_h, lat_w, cfg.image_rope_scale, 0.0);
        let mut joint_ids = Vec::with_capacity(txt_len + ref_len + img_len);
        joint_ids.extend_from_slice(&txt_ids);
        joint_ids.extend_from_slice(&ref_ids_all);
        joint_ids.extend_from_slice(&img_ids);
        let (jc, js) = build_4d_rope_tables(&joint_ids, cfg.axes_dims_rope, cfg.rope_theta);
        let d_jc = upload_f32(&jc)?;
        let d_js = upload_f32(&js)?;

        let lat_elems = img_len * in_ch;
        let noise = load_noise_f32(FluxArch::Ideogram46, lat_h, lat_w, in_ch, seed)?;
        self.ensure_latents(lat_elems)?;
        let stream = self.dit.stream();
        let noise_bytes = unsafe { std::slice::from_raw_parts(noise.as_ptr() as *const u8, lat_elems * 4) };
        dev_copy_from(self.d_latents.as_mut().unwrap(), noise_bytes, Some(stream))?;

        let sched = FlowMatchEulerScheduler::new_ideogram46(img_len, steps);
        let t_den = Instant::now();
        let d_latents = self.d_latents.as_mut().unwrap();
        let d_pred = self.d_pred.as_mut().unwrap();
        let DiTModel::Ideogram46(ref mut idit) = self.dit else { unreachable!() };
        for i in 0..steps {
            let (sigma, _, dt) = sched.step_info(i);
            let ref_arg = d_ref_opt.as_ref().map(|b| (b, ref_len));
            idit.forward(d_latents, img_len, &d_txt, txt_len, ref_arg, sigma, &d_jc, &d_js, d_pred)?;
            unsafe {
                ops_ext::rad_flux_euler_step(stream, d_latents.ptr as *mut f32, d_pred.ptr as *const f32, dt, lat_elems as i32);
            }
        }
        unsafe { rad_hip::hipStreamSynchronize(stream) };
        let denoise_ms = t_den.elapsed().as_secs_f64() * 1000.0;
        let t_vae = Instant::now();
        let (mut rgb, out_w, out_h) = self.vae.decode_to_rgb(d_latents, lat_h, lat_w)?;
        if let (Some(ref mask_bytes), Some(ref base_bytes)) = (&req.mask_image, req.reference_images.first()) {
            apply_mask_composite_rgb(&mut rgb, out_w, out_h, base_bytes, mask_bytes)?;
        }
        let encoded = encode_rgb(&rgb, out_w, out_h, req.format)?;
        let vae_ms = t_vae.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_all.elapsed().as_secs_f64() * 1000.0;
        Ok(ImageGenResult { encoded, width: out_w, height: out_h, seed, format: req.format, text_ms, denoise_ms, vae_ms, total_ms })
    }

    pub fn generate(&mut self, req: &ImageGenRequest) -> Result<ImageGenResult> {
        match self.dit {
            DiTModel::Ideogram46(_) => {
                return self.generate_ideogram46(req);
            }
            DiTModel::ZImage(_) => {
                self.ensure_no_unsupported_refs(req)?;
                return self.generate_zimage(req);
            }
            DiTModel::Qwen21(_) => {
                self.ensure_no_unsupported_refs(req)?;
                return self.generate_qwen21(req);
            }
            DiTModel::Krea2(_) => {
                self.ensure_no_unsupported_refs(req)?;
                return self.generate_krea2(req);
            }
            DiTModel::MiniMaxH3Image(_) => {
                self.ensure_no_unsupported_refs(req)?;
                return self.generate_minimax_h3_img(req);
            }
            DiTModel::MossImage(_) => {
                self.ensure_no_unsupported_refs(req)?;
                return self.generate_moss(req);
            }
            DiTModel::SenseNovaMot(_) => {
                self.ensure_no_unsupported_refs(req)?;
                return self.generate_sensenova_mot(req);
            }
            DiTModel::Flux(_) => {}
        }
        let t_all = Instant::now();
        let cfg = self.dit.cfg().clone();
        let width = ((req.width.max(64) + 15) / 16) * 16;
        let height = ((req.height.max(64) + 15) / 16) * 16;
        let lat_w = width / 16;
        let lat_h = height / 16;
        let img_len = lat_h * lat_w;
        let in_ch = cfg.in_channels;
        let steps = req.steps.unwrap_or(cfg.default_steps).max(1);
        let guidance = req.guidance_scale.unwrap_or(cfg.default_guidance);
        let seed = req.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos() as u64
        });

        let t_te = Instant::now();
        let (txt_embeds, txt_len) = self.encode_prompt(&req.prompt)?;
        let dbg = std::env::var_os("RAD_FLUX_DEBUG").is_some();
        if dbg {
            let (mut mn, mut mx, mut sq, mut nans) = (f32::INFINITY, f32::NEG_INFINITY, 0.0f64, 0usize);
            for &v in &txt_embeds {
                if !v.is_finite() { nans += 1; continue; }
                if v < mn { mn = v; }
                if v > mx { mx = v; }
                sq += (v as f64) * (v as f64);
            }
            let rms = (sq / txt_embeds.len().max(1) as f64).sqrt();
            eprintln!("[flux3-dbg] txt_embeds len={} tokens={} min={:.4} max={:.4} rms={:.4} nans={}", txt_embeds.len(), txt_len, mn, mx, rms, nans);
        }
        let d_txt = upload_f32(&txt_embeds)?;
        let use_cfg = !cfg.flow_map && !cfg.has_guidance_embed && guidance > 1.0 + 1e-4;
        let neg_pack = if use_cfg {
            let neg_p = req.negative_prompt.as_deref().unwrap_or("");
            let (ne, nl) = self.encode_prompt(neg_p)?;
            Some((upload_f32(&ne)?, nl))
        } else {
            None
        };
        let text_ms = t_te.elapsed().as_secs_f64() * 1000.0;

        let mut cond_tokens_all: Vec<f32> = Vec::new();
        let mut cond_ids_all: Vec<[f32; 4]> = Vec::new();
        if let VaeModel::Flux(ref fvae) = self.vae {
            for (idx, img_bytes) in req.reference_images.iter().enumerate() {
                let dyn_img = image::load_from_memory(img_bytes)?;
                let rw = ((dyn_img.width() as usize).clamp(64, 4096) / 16) * 16;
                let rh = ((dyn_img.height() as usize).clamp(64, 4096) / 16) * 16;
                let rgb = dyn_img
                    .resize_exact(rw as u32, rh as u32, image::imageops::FilterType::Lanczos3)
                    .to_rgb8();
                let (d_c, clh, clw) = fvae.encode_rgb_to_tokens(rgb.as_raw(), rw, rh)?;
                let mut host_c = vec![0.0f32; clh * clw * in_ch];
                let raw = unsafe { std::slice::from_raw_parts_mut(host_c.as_mut_ptr() as *mut u8, host_c.len() * 4) };
                dev_copy_to_host(&d_c, raw)?;
                cond_tokens_all.extend_from_slice(&host_c);
                if cfg.arch == FluxArch::Flux2 {
                    cond_ids_all.extend_from_slice(&make_flux2_cond_ids(clh, clw, 10.0 * (1 + idx) as f32));
                } else {
                    cond_ids_all.extend_from_slice(&make_image_ids(
                        clh,
                        clw,
                        cfg.image_rope_scale,
                        -((1 + idx) as f32),
                    ));
                }
            }
        }
        let cond_len = cond_ids_all.len();
        let d_cond_opt = if cond_len > 0 { Some(upload_f32(&cond_tokens_all)?) } else { None };
        let (cc_opt, cs_opt) = if cond_len > 0 {
            let (cc, cs) = build_4d_rope_tables(&cond_ids_all, cfg.axes_dims_rope, cfg.rope_theta);
            (Some(upload_f32(&cc)?), Some(upload_f32(&cs)?))
        } else {
            (None, None)
        };
        let rope_key = (lat_h, lat_w, txt_len);
        let temp_rope = if cond_len == 0 {
            let need_build = self.rope_cache.as_ref().map(|c| c.key != rope_key).unwrap_or(true);
            if need_build {
                let txt_ids = make_text_ids(txt_len);
                let img_ids = make_image_ids(lat_h, lat_w, cfg.image_rope_scale, 0.0);
                let (tc, ts) = build_4d_rope_tables(&txt_ids, cfg.axes_dims_rope, cfg.rope_theta);
                let (ic, is) = build_4d_rope_tables(&img_ids, cfg.axes_dims_rope, cfg.rope_theta);
                let mut joint_ids = Vec::with_capacity(txt_len + img_len);
                joint_ids.extend_from_slice(&txt_ids);
                joint_ids.extend_from_slice(&img_ids);
                let (jc, js) = build_4d_rope_tables(&joint_ids, cfg.axes_dims_rope, cfg.rope_theta);
                self.rope_cache = Some(RopeCacheEntry {
                    key: rope_key,
                    d_tc: upload_f32(&tc)?,
                    d_ts: upload_f32(&ts)?,
                    d_ic: upload_f32(&ic)?,
                    d_is: upload_f32(&is)?,
                    d_jc: upload_f32(&jc)?,
                    d_js: upload_f32(&js)?,
                });
            }
            None
        } else {
            let txt_ids = make_text_ids(txt_len);
            let img_ids = make_image_ids(lat_h, lat_w, cfg.image_rope_scale, 0.0);
            let (tc, ts) = build_4d_rope_tables(&txt_ids, cfg.axes_dims_rope, cfg.rope_theta);
            let (ic, is) = build_4d_rope_tables(&img_ids, cfg.axes_dims_rope, cfg.rope_theta);
            let mut joint_ids = Vec::with_capacity(txt_len + img_len + cond_len);
            joint_ids.extend_from_slice(&txt_ids);
            joint_ids.extend_from_slice(&img_ids);
            joint_ids.extend_from_slice(&cond_ids_all);
            let (jc, js) = build_4d_rope_tables(&joint_ids, cfg.axes_dims_rope, cfg.rope_theta);
            Some(RopeCacheEntry {
                key: rope_key,
                d_tc: upload_f32(&tc)?,
                d_ts: upload_f32(&ts)?,
                d_ic: upload_f32(&ic)?,
                d_is: upload_f32(&is)?,
                d_jc: upload_f32(&jc)?,
                d_js: upload_f32(&js)?,
            })
        };
        let neg_rope = if let Some((_, nl)) = &neg_pack {
            let nids = make_text_ids(*nl);
            let img_ids = make_image_ids(lat_h, lat_w, cfg.image_rope_scale, 0.0);
            let (ntc, nts) = build_4d_rope_tables(&nids, cfg.axes_dims_rope, cfg.rope_theta);
            let mut njids = Vec::with_capacity(*nl + img_len + cond_len);
            njids.extend_from_slice(&nids);
            njids.extend_from_slice(&img_ids);
            njids.extend_from_slice(&cond_ids_all);
            let (njc, njs) = build_4d_rope_tables(&njids, cfg.axes_dims_rope, cfg.rope_theta);
            Some((upload_f32(&ntc)?, upload_f32(&nts)?, upload_f32(&njc)?, upload_f32(&njs)?))
        } else {
            None
        };

        let lat_elems = img_len * in_ch;
        let noise = load_noise_f32(cfg.arch, lat_h, lat_w, in_ch, seed)?;
        self.ensure_latents(lat_elems)?;
        let rope_ref = temp_rope.as_ref().unwrap_or_else(|| self.rope_cache.as_ref().unwrap());
        let (d_tc, d_ts, d_ic, d_is, d_jc, d_js) = (
            &rope_ref.d_tc, &rope_ref.d_ts, &rope_ref.d_ic, &rope_ref.d_is, &rope_ref.d_jc, &rope_ref.d_js,
        );
        let stream = self.dit.stream();
        let d_latents = self.d_latents.as_mut().unwrap();
        let d_pred = self.d_pred.as_mut().unwrap();
        let noise_bytes = unsafe { std::slice::from_raw_parts(noise.as_ptr() as *const u8, lat_elems * 4) };
        dev_copy_from(d_latents, noise_bytes, Some(stream))?;
        let mut d_uncond = if use_cfg { Some(dev_alloc(lat_elems * 4)?) } else { None };

        let sched = if cfg.arch == FluxArch::Flux2 {
            FlowMatchEulerScheduler::new_flux2(img_len, steps)
        } else {
            FlowMatchEulerScheduler::new(cfg.shift, steps)
        };
        let DiTModel::Flux(ref mut fdit) = self.dit else { unreachable!() };
        fdit.reset_txt_cache();
        let t_den = Instant::now();
        for i in 0..steps {
            let (t, t_next, dt) = sched.step_info(i);
            let tgt = if cfg.flow_map { Some(t_next) } else { None };
            let cond_arg = d_cond_opt.as_ref().map(|b| (b, cond_len));
            fdit.forward(
                d_latents, img_len,
                &d_txt, txt_len,
                cond_arg,
                t, tgt, guidance,
                d_tc, d_ts, d_ic, d_is, cc_opt.as_ref(), cs_opt.as_ref(), d_jc, d_js,
                d_pred,
            )?;
            let mut cfg_blended = false;
            if use_cfg {
                if let (Some((ref d_ntxt, nl)), Some((ref d_ntc, ref d_nts, ref d_njc, ref d_njs)), Some(ref mut d_u)) =
                    (&neg_pack, &neg_rope, &mut d_uncond)
                {
                    fdit.forward(
                        d_latents, img_len,
                        d_ntxt, *nl,
                        cond_arg,
                        t, None, guidance,
                        d_ntc, d_nts, d_ic, d_is, cc_opt.as_ref(), cs_opt.as_ref(), d_njc, d_njs,
                        d_u,
                    )?;
                    unsafe {
                        ops_ext::rad_flux_euler_step(stream, d_latents.ptr as *mut f32, d_u.ptr as *const f32, dt * (1.0 - guidance), lat_elems as i32);
                        ops_ext::rad_flux_euler_step(stream, d_latents.ptr as *mut f32, d_pred.ptr as *const f32, dt * guidance, lat_elems as i32);
                    }
                    cfg_blended = true;
                }
            }
            unsafe {
                if !cfg_blended {
                    ops_ext::rad_flux_euler_step(stream, d_latents.ptr as *mut f32, d_pred.ptr as *const f32, dt, lat_elems as i32);
                }
                if dbg {
                    rad_hip::hipStreamSynchronize(stream);
                }
            }
        }
        unsafe { rad_hip::hipStreamSynchronize(stream) };
        let denoise_ms = t_den.elapsed().as_secs_f64() * 1000.0;
        Self::maybe_dump_latents(d_latents, lat_elems)?;

        let t_vae = Instant::now();
        let (mut rgb, out_w, out_h) = self.vae.decode_to_rgb(d_latents, lat_h, lat_w)?;
        if let (Some(ref mask_bytes), Some(ref base_bytes)) = (&req.mask_image, req.reference_images.first()) {
            apply_mask_composite_rgb(&mut rgb, out_w, out_h, base_bytes, mask_bytes)?;
        }
        let encoded = encode_rgb(&rgb, out_w, out_h, req.format)?;
        let vae_ms = t_vae.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_all.elapsed().as_secs_f64() * 1000.0;

        Ok(ImageGenResult { encoded, width: out_w, height: out_h, seed, format: req.format, text_ms, denoise_ms, vae_ms, total_ms })
    }
}

const fn make_crc32_tables() -> [[u32; 256]; 4] {
    let mut t = [[0u32; 256]; 4];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if (c & 1) != 0 { 0xEDB8_8320u32 ^ (c >> 1) } else { c >> 1 };
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut s = 1usize;
    while s < 4 {
        let mut j = 0usize;
        while j < 256 {
            let p = t[s - 1][j];
            t[s][j] = (p >> 8) ^ t[0][(p & 0xFF) as usize];
            j += 1;
        }
        s += 1;
    }
    t
}

const CRC32_T: [[u32; 256]; 4] = make_crc32_tables();

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    let mut chunks = data.chunks_exact(4);
    for ch in chunks.by_ref() {
        c ^= u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
        c = CRC32_T[3][(c & 0xFF) as usize]
            ^ CRC32_T[2][((c >> 8) & 0xFF) as usize]
            ^ CRC32_T[1][((c >> 16) & 0xFF) as usize]
            ^ CRC32_T[0][(c >> 24) as usize];
    }
    for &b in chunks.remainder() {
        c = (c >> 8) ^ CRC32_T[0][((c ^ b as u32) & 0xFF) as usize];
    }
    !c
}

fn encode_png_stored_rgb(rgb: &[u8], w: usize, h: usize) -> Result<Vec<u8>> {
    let row_rgb = w * 3;
    if w == 0 || h == 0 || rgb.len() != h * row_rgb {
        anyhow::bail!("invalid rgb buffer size");
    }
    let row_raw = row_rgb + 1;
    let raw_len = h * row_raw;
    let n_blocks = raw_len.div_ceil(65535);
    let idat_len = 2 + n_blocks * 5 + raw_len + 4;
    let mut out = Vec::with_capacity(8 + 25 + 12 + idat_len + 12);
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

    out.extend_from_slice(&13u32.to_be_bytes());
    let ihdr_start = out.len();
    out.extend_from_slice(b"IHDR");
    out.extend_from_slice(&(w as u32).to_be_bytes());
    out.extend_from_slice(&(h as u32).to_be_bytes());
    out.extend_from_slice(&[8, 2, 0, 0, 0]);
    let ihdr_crc = crc32_ieee(&out[ihdr_start..]);
    out.extend_from_slice(&ihdr_crc.to_be_bytes());

    out.extend_from_slice(&(idat_len as u32).to_be_bytes());
    let idat_start = out.len();
    out.extend_from_slice(b"IDAT");
    out.extend_from_slice(&[0x78, 0x01]);

    let mut rem_raw = raw_len;
    let mut blk_rem = 0usize;
    let mut s1 = 1u32;
    let mut s2 = 0u32;

    for y in 0..h {
        if blk_rem == 0 {
            let bl = rem_raw.min(65535);
            let bfinal = u8::from(bl == rem_raw);
            let bl16 = bl as u16;
            out.push(bfinal);
            out.extend_from_slice(&bl16.to_le_bytes());
            out.extend_from_slice(&(!bl16).to_le_bytes());
            blk_rem = bl;
            rem_raw -= bl;
        }
        out.push(0u8);
        blk_rem -= 1;
        s2 += s1;
        if s2 >= 65521 {
            s2 -= 65521;
        }
        let mut row = &rgb[y * row_rgb..(y + 1) * row_rgb];
        for chunk in row.chunks(5000) {
            for &b in chunk {
                s1 += b as u32;
                s2 += s1;
            }
            s1 %= 65521;
            s2 %= 65521;
        }
        while !row.is_empty() {
            if blk_rem == 0 {
                let bl = rem_raw.min(65535);
                let bfinal = u8::from(bl == rem_raw);
                let bl16 = bl as u16;
                out.push(bfinal);
                out.extend_from_slice(&bl16.to_le_bytes());
                out.extend_from_slice(&(!bl16).to_le_bytes());
                blk_rem = bl;
                rem_raw -= bl;
            }
            let take = row.len().min(blk_rem);
            out.extend_from_slice(&row[..take]);
            row = &row[take..];
            blk_rem -= take;
        }
    }
    let adler = (s2 << 16) | s1;
    out.extend_from_slice(&adler.to_be_bytes());
    let idat_crc = crc32_ieee(&out[idat_start..]);
    out.extend_from_slice(&idat_crc.to_be_bytes());
    out.extend_from_slice(&[0, 0, 0, 0, b'I', b'E', b'N', b'D', 0xAE, 0x42, 0x60, 0x82]);
    Ok(out)
}

pub fn encode_rgb(rgb: &[u8], w: usize, h: usize, fmt: ImageFormat) -> Result<Vec<u8>> {
    if fmt == ImageFormat::Png {
        return encode_png_stored_rgb(rgb, w, h);
    }
    let mut buf = Cursor::new(Vec::new());
    let img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_raw(w as u32, h as u32, rgb.to_vec())
        .ok_or_else(|| anyhow::anyhow!("invalid rgb buffer size"))?;
    let ifmt = match fmt {
        ImageFormat::Png => ImgFmt::Png,
        ImageFormat::Jpeg => ImgFmt::Jpeg,
        ImageFormat::Webp => ImgFmt::WebP,
    };
    img.write_to(&mut buf, ifmt)?;
    Ok(buf.into_inner())
}

pub fn apply_mask_composite_rgb(
    edited_rgb: &mut [u8],
    out_w: usize,
    out_h: usize,
    base_bytes: &[u8],
    mask_bytes: &[u8],
) -> Result<()> {
    let base_img = image::load_from_memory(base_bytes)?
        .resize_exact(out_w as u32, out_h as u32, image::imageops::FilterType::Lanczos3)
        .to_rgb8();
    let mask_img = image::load_from_memory(mask_bytes)?
        .resize_exact(out_w as u32, out_h as u32, image::imageops::FilterType::Triangle)
        .to_luma8();
    let base_raw = base_img.as_raw();
    let mask_raw = mask_img.as_raw();
    for i in 0..(out_w * out_h) {
        let a = mask_raw[i] as f32 / 255.0;
        let inv = 1.0 - a;
        let o = i * 3;
        for c in 0..3 {
            let v = (edited_rgb[o + c] as f32) * a + (base_raw[o + c] as f32) * inv;
            edited_rgb[o + c] = v.round().clamp(0.0, 255.0) as u8;
        }
    }
    Ok(())
}

pub fn decode_b64_or_path(spec: &str) -> Result<Vec<u8>> {
    if let Some(rest) = spec.strip_prefix("data:") {
        if let Some((_, b64)) = rest.split_once(";base64,") {
            return Ok(base64::engine::general_purpose::STANDARD.decode(b64)?);
        }
    }
    if Path::new(spec).is_file() {
        return Ok(std::fs::read(spec)?);
    }
    Ok(base64::engine::general_purpose::STANDARD.decode(spec)?)
}
