use anyhow::Result;
use base64::Engine as _;
use image::{ImageBuffer, ImageFormat as ImgFmt, Rgb};
use rad_core::arch::ops_ext;
use rad_core::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, upload_f32};
use rad_hip::DevBuf;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::time::Instant;
use crate::config::FluxArch;
use crate::dit::Flux3DiT;
use crate::scheduler::{build_4d_rope_tables, make_flux2_cond_ids, make_image_ids, make_text_ids, FlowMatchEulerScheduler, SplitMixRng};
use crate::text_enc::Flux3TextEncoder;
use crate::vae::Flux2Vae;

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

pub struct Flux3Pipeline {
    pub dit: Flux3DiT,
    pub vae: Flux2Vae,
    pub text_enc: Option<Flux3TextEncoder>,
    te_path: PathBuf,
    tok_path: PathBuf,
    prefer_q4: bool,
    prompt_cache: Vec<(String, Vec<f32>, usize)>,
    rope_cache: Option<RopeCacheEntry>,
    lat_cap: usize,
    d_latents: Option<DevBuf>,
    d_pred: Option<DevBuf>,
}

impl Flux3Pipeline {
    pub fn load(
        dit_path: &Path,
        vae_path: &Path,
        text_encoder_path: &Path,
        tokenizer_path: &Path,
        prefer_q4: bool,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let dit = Flux3DiT::load(dit_path, prefer_q4)?;
        let vae = Flux2Vae::load(vae_path)?;
        let mut free_b: usize = 0;
        let mut tot_b: usize = 0;
        let low_vram = unsafe { rad_hip::hipMemGetInfo(&mut free_b, &mut tot_b) } == rad_hip::HIP_SUCCESS
            && free_b < 16 * 1024 * 1024 * 1024;
        let offload_te = dit.cfg.arch == FluxArch::Flux2
            && dit.cfg.joint_attention_dim >= 15360
            && (low_vram || std::env::var("RAD_FLUX_OFFLOAD_TE").map(|v| v == "1").unwrap_or(false));
        let text_enc = if offload_te {
            None
        } else {
            Some(Flux3TextEncoder::load(
                text_encoder_path,
                tokenizer_path,
                dit.cfg.pad_multiple,
                dit.cfg.text_out_layers.clone(),
                dit.cfg.prompt_template,
                prefer_q4,
            )?)
        };
        eprintln!(
            "rad-image {:?} pipeline ready in {:.2}s (flow_map={}, guidance_embed={}, offload_te={}, steps={}, q4={})",
            dit.cfg.arch,
            t0.elapsed().as_secs_f64(),
            dit.cfg.flow_map,
            dit.cfg.has_guidance_embed,
            offload_te,
            dit.cfg.default_steps,
            prefer_q4
        );
        Ok(Self {
            dit,
            vae,
            text_enc,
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
        let mut te = Flux3TextEncoder::load(
            &self.te_path,
            &self.tok_path,
            self.dit.cfg.pad_multiple,
            self.dit.cfg.text_out_layers.clone(),
            self.dit.cfg.prompt_template,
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

    pub fn generate(&mut self, req: &ImageGenRequest) -> Result<ImageGenResult> {
        let t_all = Instant::now();
        let width = ((req.width.max(64) + 15) / 16) * 16;
        let height = ((req.height.max(64) + 15) / 16) * 16;
        let lat_w = width / 16;
        let lat_h = height / 16;
        let img_len = lat_h * lat_w;
        let in_ch = self.dit.cfg.in_channels;
        let steps = req.steps.unwrap_or(self.dit.cfg.default_steps).max(1);
        let guidance = req.guidance_scale.unwrap_or(self.dit.cfg.default_guidance);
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
        let use_cfg = !self.dit.cfg.flow_map && !self.dit.cfg.has_guidance_embed && guidance > 1.0 + 1e-4;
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
        for (idx, img_bytes) in req.reference_images.iter().enumerate() {
            let dyn_img = image::load_from_memory(img_bytes)?;
            let rw = ((dyn_img.width() as usize).clamp(64, 4096) / 16) * 16;
            let rh = ((dyn_img.height() as usize).clamp(64, 4096) / 16) * 16;
            let rgb = dyn_img
                .resize_exact(rw as u32, rh as u32, image::imageops::FilterType::Lanczos3)
                .to_rgb8();
            let (d_c, clh, clw) = self.vae.encode_rgb_to_tokens(rgb.as_raw(), rw, rh)?;
            let mut host_c = vec![0.0f32; clh * clw * in_ch];
            let raw = unsafe { std::slice::from_raw_parts_mut(host_c.as_mut_ptr() as *mut u8, host_c.len() * 4) };
            dev_copy_to_host(&d_c, raw)?;
            cond_tokens_all.extend_from_slice(&host_c);
            if self.dit.cfg.arch == FluxArch::Flux2 {
                cond_ids_all.extend_from_slice(&make_flux2_cond_ids(clh, clw, 10.0 * (1 + idx) as f32));
            } else {
                cond_ids_all.extend_from_slice(&make_image_ids(
                    clh,
                    clw,
                    self.dit.cfg.image_rope_scale,
                    -((1 + idx) as f32),
                ));
            }
        }
        let cond_len = cond_ids_all.len();
        let d_cond_opt = if cond_len > 0 {
            Some(upload_f32(&cond_tokens_all)?)
        } else {
            None
        };

        let (cc_opt, cs_opt) = if cond_len > 0 {
            let (cc, cs) = build_4d_rope_tables(&cond_ids_all, self.dit.cfg.axes_dims_rope, self.dit.cfg.rope_theta);
            (Some(upload_f32(&cc)?), Some(upload_f32(&cs)?))
        } else {
            (None, None)
        };
        let rope_key = (lat_h, lat_w, txt_len);
        let temp_rope = if cond_len == 0 {
            let need_build = self.rope_cache.as_ref().map(|c| c.key != rope_key).unwrap_or(true);
            if need_build {
                let txt_ids = make_text_ids(txt_len);
                let img_ids = make_image_ids(lat_h, lat_w, self.dit.cfg.image_rope_scale, 0.0);
                let (tc, ts) = build_4d_rope_tables(&txt_ids, self.dit.cfg.axes_dims_rope, self.dit.cfg.rope_theta);
                let (ic, is) = build_4d_rope_tables(&img_ids, self.dit.cfg.axes_dims_rope, self.dit.cfg.rope_theta);
                let mut joint_ids = Vec::with_capacity(txt_len + img_len);
                joint_ids.extend_from_slice(&txt_ids);
                joint_ids.extend_from_slice(&img_ids);
                let (jc, js) = build_4d_rope_tables(&joint_ids, self.dit.cfg.axes_dims_rope, self.dit.cfg.rope_theta);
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
            let img_ids = make_image_ids(lat_h, lat_w, self.dit.cfg.image_rope_scale, 0.0);
            let (tc, ts) = build_4d_rope_tables(&txt_ids, self.dit.cfg.axes_dims_rope, self.dit.cfg.rope_theta);
            let (ic, is) = build_4d_rope_tables(&img_ids, self.dit.cfg.axes_dims_rope, self.dit.cfg.rope_theta);
            let mut joint_ids = Vec::with_capacity(txt_len + img_len + cond_len);
            joint_ids.extend_from_slice(&txt_ids);
            joint_ids.extend_from_slice(&img_ids);
            joint_ids.extend_from_slice(&cond_ids_all);
            let (jc, js) = build_4d_rope_tables(&joint_ids, self.dit.cfg.axes_dims_rope, self.dit.cfg.rope_theta);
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
        let rope_ref = temp_rope.as_ref().unwrap_or_else(|| self.rope_cache.as_ref().unwrap());
        let (d_tc, d_ts, d_ic, d_is, d_jc, d_js) = (
            &rope_ref.d_tc,
            &rope_ref.d_ts,
            &rope_ref.d_ic,
            &rope_ref.d_is,
            &rope_ref.d_jc,
            &rope_ref.d_js,
        );

        let neg_rope = if let Some((_, nl)) = &neg_pack {
            let nids = make_text_ids(*nl);
            let img_ids = make_image_ids(lat_h, lat_w, self.dit.cfg.image_rope_scale, 0.0);
            let (ntc, nts) = build_4d_rope_tables(&nids, self.dit.cfg.axes_dims_rope, self.dit.cfg.rope_theta);
            let mut njids = Vec::with_capacity(*nl + img_len + cond_len);
            njids.extend_from_slice(&nids);
            njids.extend_from_slice(&img_ids);
            njids.extend_from_slice(&cond_ids_all);
            let (njc, njs) = build_4d_rope_tables(&njids, self.dit.cfg.axes_dims_rope, self.dit.cfg.rope_theta);
            Some((upload_f32(&ntc)?, upload_f32(&nts)?, upload_f32(&njc)?, upload_f32(&njs)?))
        } else {
            None
        };

        let mut rng = SplitMixRng::new(seed);
        let lat_elems = img_len * in_ch;
        let mut noise = vec![0.0f32; lat_elems];
        rng.fill_randn(&mut noise);
        if lat_elems > self.lat_cap || self.d_latents.is_none() || self.d_pred.is_none() {
            self.d_latents = Some(dev_alloc(lat_elems * 4)?);
            self.d_pred = Some(dev_alloc(lat_elems * 4)?);
            self.lat_cap = lat_elems;
        }
        let d_latents = self.d_latents.as_mut().unwrap();
        let d_pred = self.d_pred.as_mut().unwrap();
        let noise_bytes = unsafe { std::slice::from_raw_parts(noise.as_ptr() as *const u8, lat_elems * 4) };
        dev_copy_from(d_latents, noise_bytes, Some(self.dit.stream()))?;
        let mut d_uncond = if use_cfg {
            Some(dev_alloc(lat_elems * 4)?)
        } else {
            None
        };

        let sched = if self.dit.cfg.arch == FluxArch::Flux2 {
            FlowMatchEulerScheduler::new_flux2(img_len, steps)
        } else {
            FlowMatchEulerScheduler::new(self.dit.cfg.shift, steps)
        };
        self.dit.reset_txt_cache();
        let t_den = Instant::now();
        for i in 0..steps {
            let (t, t_next, dt) = sched.step_info(i);
            let tgt = if self.dit.cfg.flow_map { Some(t_next) } else { None };
            let cond_arg = d_cond_opt.as_ref().map(|b| (b, cond_len));
            self.dit.forward(
                d_latents, img_len,
                &d_txt, txt_len,
                cond_arg,
                t, tgt, guidance,
                d_tc, d_ts,
                d_ic, d_is,
                cc_opt.as_ref(), cs_opt.as_ref(),
                d_jc, d_js,
                d_pred,
            )?;
            let mut cfg_blended = false;
            if use_cfg {
                if let (Some((ref d_ntxt, nl)), Some((ref d_ntc, ref d_nts, ref d_njc, ref d_njs)), Some(ref mut d_u)) =
                    (&neg_pack, &neg_rope, &mut d_uncond)
                {
                    self.dit.forward(
                        d_latents, img_len,
                        d_ntxt, *nl,
                        cond_arg,
                        t, None, guidance,
                        d_ntc, d_nts,
                        d_ic, d_is,
                        cc_opt.as_ref(), cs_opt.as_ref(),
                        d_njc, d_njs,
                        d_u,
                    )?;
                    unsafe {
                        ops_ext::rad_flux_euler_step(
                            self.dit.stream(),
                            d_latents.ptr as *mut f32,
                            d_u.ptr as *const f32,
                            dt * (1.0 - guidance),
                            (img_len * in_ch) as i32,
                        );
                        ops_ext::rad_flux_euler_step(
                            self.dit.stream(),
                            d_latents.ptr as *mut f32,
                            d_pred.ptr as *const f32,
                            dt * guidance,
                            (img_len * in_ch) as i32,
                        );
                    }
                    cfg_blended = true;
                }
            }
            unsafe {
                if !cfg_blended {
                    ops_ext::rad_flux_euler_step(
                        self.dit.stream(),
                        d_latents.ptr as *mut f32,
                        d_pred.ptr as *const f32,
                        dt,
                        (img_len * in_ch) as i32,
                    );
                }
                if dbg {
                    rad_hip::hipStreamSynchronize(self.dit.stream());
                }
            }
            if dbg && (i == 0 || i == steps - 1) {
                let mut ph = vec![0.0f32; img_len * in_ch];
                let mut lh = vec![0.0f32; img_len * in_ch];
                let pb = unsafe { std::slice::from_raw_parts_mut(ph.as_mut_ptr() as *mut u8, ph.len() * 4) };
                let lb = unsafe { std::slice::from_raw_parts_mut(lh.as_mut_ptr() as *mut u8, lh.len() * 4) };
                dev_copy_to_host(d_pred, pb)?;
                dev_copy_to_host(d_latents, lb)?;
                let stats = |v: &[f32]| -> (f32, f32, f64, usize) {
                    let (mut mn, mut mx, mut sq, mut na) = (f32::INFINITY, f32::NEG_INFINITY, 0.0f64, 0usize);
                    for &x in v {
                        if !x.is_finite() { na += 1; continue; }
                        if x < mn { mn = x; }
                        if x > mx { mx = x; }
                        sq += (x as f64) * (x as f64);
                    }
                    (mn, mx, (sq / v.len().max(1) as f64).sqrt(), na)
                };
                let sp = stats(&ph);
                let sl = stats(&lh);
                eprintln!("[flux3-dbg] step={i} t={t:.4} dt={dt:.4} pred=(min={:.3},max={:.3},rms={:.3},nan={}) lat=(min={:.3},max={:.3},rms={:.3},nan={})", sp.0, sp.1, sp.2, sp.3, sl.0, sl.1, sl.2, sl.3);
            }
        }
        unsafe { rad_hip::hipStreamSynchronize(self.dit.stream()) };
        let denoise_ms = t_den.elapsed().as_secs_f64() * 1000.0;

        let t_vae = Instant::now();
        let (rgb, out_w, out_h) = self.vae.decode_to_rgb(d_latents, lat_h, lat_w)?;
        let encoded = encode_rgb(&rgb, out_w, out_h, req.format)?;
        let vae_ms = t_vae.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_all.elapsed().as_secs_f64() * 1000.0;

        Ok(ImageGenResult {
            encoded,
            width: out_w,
            height: out_h,
            seed,
            format: req.format,
            text_ms,
            denoise_ms,
            vae_ms,
            total_ms,
        })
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
