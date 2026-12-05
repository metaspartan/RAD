use anyhow::{anyhow, Result};
use rad_gguf::GgufFile;
use std::path::Path;
use crate::weights::dequant;

pub struct GgufLora {
    file: GgufFile,
    pub alpha: f32,
}

impl GgufLora {
    pub fn open(path: &Path) -> Result<Self> {
        let file = GgufFile::open(path)?;
        let alpha = file
            .kv_f32("adapter.lora.alpha")
            .or_else(|| file.kv_f32("adapter.lora_alpha"))
            .unwrap_or(1.0f32);
        Ok(Self { file, alpha })
    }

    pub fn has_pair(&self, weight_name: &str) -> bool {
        let a = format!("{weight_name}.lora_a");
        let b = format!("{weight_name}.lora_b");
        self.file.has_tensor(&a) && self.file.has_tensor(&b)
    }

    pub fn apply_2d(&self, weight_name: &str, w_f32: &mut [f32], n_out: usize, n_in: usize) -> Result<()> {
        let a_name = format!("{weight_name}.lora_a");
        let b_name = format!("{weight_name}.lora_b");
        let ta = self.file.tensors.get(&a_name).ok_or_else(|| anyhow!("missing {a_name}"))?;
        let tb = self.file.tensors.get(&b_name).ok_or_else(|| anyhow!("missing {b_name}"))?;
        let ba = self.file.tensor_bytes(&a_name).ok_or_else(|| anyhow!("missing bytes {a_name}"))?;
        let bb = self.file.tensor_bytes(&b_name).ok_or_else(|| anyhow!("missing bytes {b_name}"))?;
        let a0 = ta.dims[0] as usize;
        let a1 = ta.dims[1] as usize;
        let b0 = tb.dims[0] as usize;
        let b1 = tb.dims[1] as usize;
        let is_linear = a0 == n_in && b1 == n_out && a1 == b0 && a1 > 0;
        let is_embd = a1 == n_out && b1 == n_in && a0 == b0 && a0 > 0;
        if !is_linear && !is_embd {
            anyhow::bail!(
                "gguf lora 2D shape mismatch for {weight_name}: A=[{a0},{a1}] B=[{b0},{b1}] W=[{n_in},{n_out}]"
            );
        }
        let rank = if is_linear { a1 } else { a0 };
        let a_vals = dequant::dequant_gguf_to_f32(ta.ggml_type, ba, a0 * a1);
        let b_vals = dequant::dequant_gguf_to_f32(tb.ggml_type, bb, b0 * b1);
        let scale = self.alpha / (rank as f32);
        let n_thr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16).max(1);
        let rows_per_t = (n_out + n_thr - 1) / n_thr;
        std::thread::scope(|sc| {
            for (ti, dst_chunk) in w_f32.chunks_mut(rows_per_t * n_in).enumerate() {
                let r0 = ti * rows_per_t;
                let cnt = dst_chunk.len() / n_in;
                let a_r = &a_vals;
                let b_r = &b_vals;
                sc.spawn(move || {
                    if is_linear {
                        for lr in 0..cnt {
                            let r = r0 + lr;
                            let dst = &mut dst_chunk[lr * n_in..(lr + 1) * n_in];
                            for k in 0..rank {
                                let bk = b_r[r * rank + k] * scale;
                                if bk == 0.0 {
                                    continue;
                                }
                                let ak = &a_r[k * n_in..(k + 1) * n_in];
                                for c in 0..n_in {
                                    dst[c] += bk * ak[c];
                                }
                            }
                        }
                    } else {
                        for lr in 0..cnt {
                            let r = r0 + lr;
                            let dst = &mut dst_chunk[lr * n_in..(lr + 1) * n_in];
                            for k in 0..rank {
                                let ak = a_r[r * rank + k] * scale;
                                if ak == 0.0 {
                                    continue;
                                }
                                for c in 0..n_in {
                                    dst[c] += ak * b_r[c * rank + k];
                                }
                            }
                        }
                    }
                });
            }
        });
        Ok(())
    }

    pub fn expert_slice_meta(&self, weight_name: &str, n_exp: usize, n_out: usize, n_in: usize) -> Result<Option<ExpertLoraMeta>> {
        if !self.has_pair(weight_name) {
            return Ok(None);
        }
        let a_name = format!("{weight_name}.lora_a");
        let b_name = format!("{weight_name}.lora_b");
        let ta = self.file.tensors.get(&a_name).ok_or_else(|| anyhow!("missing {a_name}"))?;
        let tb = self.file.tensors.get(&b_name).ok_or_else(|| anyhow!("missing {b_name}"))?;
        if ta.n_dims < 3 || tb.n_dims < 3 {
            return Ok(None);
        }
        let a_in = ta.dims[0] as usize;
        let rank = ta.dims[1] as usize;
        let a_exp = ta.dims[2] as usize;
        let b_r = tb.dims[0] as usize;
        let b_out = tb.dims[1] as usize;
        let b_exp = tb.dims[2] as usize;
        if a_in != n_in || b_out != n_out || b_r != rank || a_exp != n_exp || b_exp != n_exp || rank == 0 {
            anyhow::bail!(
                "gguf lora 3D shape mismatch for {weight_name}: A=[{a_in},{rank},{a_exp}] B=[{b_r},{b_out},{b_exp}] W=[{n_in},{n_out},{n_exp}]"
            );
        }
        let (a_be, a_bb) = rad_gguf::ggml_type_block(ta.ggml_type);
        let (b_be, b_bb) = rad_gguf::ggml_type_block(tb.ggml_type);
        let a_exp_bytes = ((n_in * rank) / a_be as usize) * a_bb as usize;
        let b_exp_bytes = ((rank * n_out) / b_be as usize) * b_bb as usize;
        Ok(Some(ExpertLoraMeta {
            a_name,
            b_name,
            a_type: ta.ggml_type,
            b_type: tb.ggml_type,
            a_exp_bytes,
            b_exp_bytes,
            rank,
            scale: self.alpha / (rank as f32),
        }))
    }

    pub fn apply_expert_3d(&self, meta: &ExpertLoraMeta, ei: usize, w_f32: &mut [f32], n_out: usize, n_in: usize) {
        let Some(ba) = self.file.tensor_bytes(&meta.a_name) else { return; };
        let Some(bb) = self.file.tensor_bytes(&meta.b_name) else { return; };
        let sa = &ba[ei * meta.a_exp_bytes..(ei + 1) * meta.a_exp_bytes];
        let sb = &bb[ei * meta.b_exp_bytes..(ei + 1) * meta.b_exp_bytes];
        let a_vals = dequant::dequant_gguf_to_f32(meta.a_type, sa, meta.rank * n_in);
        let b_vals = dequant::dequant_gguf_to_f32(meta.b_type, sb, n_out * meta.rank);
        for r in 0..n_out {
            let dst = &mut w_f32[r * n_in..(r + 1) * n_in];
            for k in 0..meta.rank {
                let bk = b_vals[r * meta.rank + k] * meta.scale;
                if bk == 0.0 {
                    continue;
                }
                let ak = &a_vals[k * n_in..(k + 1) * n_in];
                for c in 0..n_in {
                    dst[c] += bk * ak[c];
                }
            }
        }
    }
}

pub struct ExpertLoraMeta {
    pub a_name: String,
    pub b_name: String,
    pub a_type: u32,
    pub b_type: u32,
    pub a_exp_bytes: usize,
    pub b_exp_bytes: usize,
    pub rank: usize,
    pub scale: f32,
}
