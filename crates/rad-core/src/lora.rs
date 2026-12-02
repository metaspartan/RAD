use anyhow::{anyhow, Result};
use rad_hip::{DevBuf, HipStream};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::path::Path;
use crate::arch::ops_ext;
use crate::ops;

const LORA_MAGIC: &[u8; 8] = b"RADLORA1";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoraMetadata {
    pub base_model: String,
    pub teacher_model: Option<String>,
    pub hidden_dim: usize,
    pub vocab_size: usize,
    pub rank: usize,
    pub alpha: f32,
    pub train_steps: usize,
    pub initial_loss: f32,
    pub final_loss: f32,
}

#[derive(Debug, Clone)]
pub struct LoraWeights {
    pub meta: LoraMetadata,
    pub a_h: Vec<f32>,
    pub b_h: Vec<f32>,
    pub a_o: Vec<f32>,
    pub b_o: Vec<f32>,
}

impl LoraWeights {
    pub fn init_random(
        base_model: String,
        teacher_model: Option<String>,
        hidden_dim: usize,
        vocab_size: usize,
        rank: usize,
        alpha: f32,
        seed: u64,
    ) -> Self {
        let mut s = seed ^ 0x9e3779b97f4a7c15;
        let mut next_f = || -> f32 {
            s = s.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^= z >> 31;
            let u = ((z >> 40) as f32) / ((1u64 << 24) as f32);
            (u - 0.5) * 2.0
        };
        let scale_a = (1.0 / (hidden_dim as f32).sqrt()) * 0.5;
        let mut a_h = vec![0.0f32; rank * hidden_dim];
        let mut a_o = vec![0.0f32; rank * hidden_dim];
        for v in &mut a_h {
            *v = next_f() * scale_a;
        }
        for v in &mut a_o {
            *v = next_f() * scale_a;
        }
        let b_h = vec![0.0f32; hidden_dim * rank];
        let b_o = vec![0.0f32; vocab_size * rank];
        Self {
            meta: LoraMetadata {
                base_model,
                teacher_model,
                hidden_dim,
                vocab_size,
                rank,
                alpha,
                train_steps: 0,
                initial_loss: 0.0,
                final_loss: 0.0,
            },
            a_h,
            b_h,
            a_o,
            b_o,
        }
    }

    pub fn scale(&self) -> f32 {
        self.meta.alpha / (self.meta.rank.max(1) as f32)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let meta_json = serde_json::to_vec(&self.meta)?;
        let mut f = std::fs::File::create(path)?;
        f.write_all(LORA_MAGIC)?;
        f.write_all(&(meta_json.len() as u32).to_le_bytes())?;
        f.write_all(&meta_json)?;
        for slice in [&self.a_h, &self.b_h, &self.a_o, &self.b_o] {
            let bytes = unsafe {
                std::slice::from_raw_parts(slice.as_ptr() as *const u8, slice.len() * 4)
            };
            f.write_all(bytes)?;
        }
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let mut f = std::fs::File::open(path)?;
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)?;
        if &magic != LORA_MAGIC {
            return Err(anyhow!("invalid radlora magic in {}", path.display()));
        }
        let mut len_b = [0u8; 4];
        f.read_exact(&mut len_b)?;
        let meta_len = u32::from_le_bytes(len_b) as usize;
        let mut meta_buf = vec![0u8; meta_len];
        f.read_exact(&mut meta_buf)?;
        let meta: LoraMetadata = serde_json::from_slice(&meta_buf)?;
        let read_vec = |file: &mut std::fs::File, n: usize| -> Result<Vec<f32>> {
            let mut v = vec![0.0f32; n];
            let raw = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4) };
            file.read_exact(raw)?;
            Ok(v)
        };
        let r = meta.rank;
        let e = meta.hidden_dim;
        let v = meta.vocab_size;
        let a_h = read_vec(&mut f, r * e)?;
        let b_h = read_vec(&mut f, e * r)?;
        let a_o = read_vec(&mut f, r * e)?;
        let b_o = read_vec(&mut f, v * r)?;
        Ok(Self { meta, a_h, b_h, a_o, b_o })
    }
}

pub struct LoraGpuAdapter {
    pub meta: LoraMetadata,
    pub vocab_padded: usize,
    pub max_batch: usize,
    d_ah: DevBuf,
    d_bh_scaled: DevBuf,
    d_ao: DevBuf,
    d_bo_scaled: DevBuf,
    d_tmp_r: DevBuf,
    d_tmp_e: DevBuf,
    d_tmp_v: DevBuf,
}

impl LoraGpuAdapter {
    pub fn from_weights(w: &LoraWeights, vocab_padded: usize, max_batch: usize) -> Result<Self> {
        let r = w.meta.rank;
        let e = w.meta.hidden_dim;
        let v_un = w.meta.vocab_size;
        let vp = vocab_padded.max(v_un);
        let sc = w.scale();
        let bh_scaled: Vec<f32> = w.b_h.iter().map(|&x| x * sc).collect();
        let mut bo_scaled = vec![0.0f32; vp * r];
        for i in 0..(v_un * r) {
            bo_scaled[i] = w.b_o[i] * sc;
        }
        let up = |data: &[f32]| -> Result<DevBuf> {
            let mut b = DevBuf::new(data.len() * 4).map_err(|rc| anyhow!("DevBuf alloc failed rc={rc}"))?;
            let raw = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
            b.copy_from(raw, None).map_err(|rc| anyhow!("DevBuf copy failed rc={rc}"))?;
            Ok(b)
        };
        let mb = max_batch.max(1);
        Ok(Self {
            meta: w.meta.clone(),
            vocab_padded: vp,
            max_batch: mb,
            d_ah: up(&w.a_h)?,
            d_bh_scaled: up(&bh_scaled)?,
            d_ao: up(&w.a_o)?,
            d_bo_scaled: up(&bo_scaled)?,
            d_tmp_r: DevBuf::new(mb * r * 4).map_err(|rc| anyhow!("DevBuf alloc failed rc={rc}"))?,
            d_tmp_e: DevBuf::new(mb * e * 4).map_err(|rc| anyhow!("DevBuf alloc failed rc={rc}"))?,
            d_tmp_v: DevBuf::new(mb * vp * 4).map_err(|rc| anyhow!("DevBuf alloc failed rc={rc}"))?,
        })
    }

    pub unsafe fn apply_logits(&self, s: HipStream, h_ptr: *const f32, logits_ptr: *mut f32, batch: usize) {
        if batch == 0 || batch > self.max_batch {
            return;
        }
        let r = self.meta.rank as i32;
        let e = self.meta.hidden_dim as i32;
        let vp = self.vocab_padded as i32;
        let bi = batch as i32;
        let tr = self.d_tmp_r.ptr as *mut f32;
        let te = self.d_tmp_e.ptr as *mut f32;
        let tv = self.d_tmp_v.ptr as *mut f32;
        if batch == 1 {
            ops::rad_gemv_f32(s, self.d_ah.ptr as *const f32, h_ptr, tr, r, e);
            ops_ext::rad_flux_silu(s, tr, tr, r);
            ops::rad_gemv_f32(s, self.d_bh_scaled.ptr as *const f32, tr, te, e, r);
            ops::rad_vec_add(s, h_ptr, te, te, e);
            ops::rad_gemv_f32(s, self.d_ao.ptr as *const f32, te, tr, r, e);
            ops::rad_gemv_f32(s, self.d_bo_scaled.ptr as *const f32, tr, tv, vp, r);
            ops::rad_vec_add(s, logits_ptr, tv, logits_ptr, vp);
        } else {
            ops::rad_gemm_f32(s, self.d_ah.ptr as *const f32, h_ptr, tr, r, e, bi);
            ops_ext::rad_flux_silu(s, tr, tr, bi * r);
            ops::rad_gemm_f32(s, self.d_bh_scaled.ptr as *const f32, tr, te, e, r, bi);
            ops::rad_vec_add(s, h_ptr, te, te, bi * e);
            ops::rad_gemm_f32(s, self.d_ao.ptr as *const f32, te, tr, r, e, bi);
            ops::rad_gemm_f32(s, self.d_bo_scaled.ptr as *const f32, tr, tv, vp, r, bi);
            ops::rad_vec_add(s, logits_ptr, tv, logits_ptr, bi * vp);
        }
    }
}
