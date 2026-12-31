use anyhow::Result;
use rad_hip::{DevBuf, HipStream};
use std::sync::{Mutex, OnceLock};
use crate::ops;
use crate::weights::dev_alloc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearFormat {
    Q1_0,
    Q2_0,
    Q4_0,
    Q8_0,
    Exl3I8(u8),
    Bf16,
    F32,
    TtResident(i64),
}

pub struct GpuLoraAdapter {
    pub a: DevBuf,
    pub b: DevBuf,
    pub rank: usize,
}

pub struct GpuLinear {
    pub w: DevBuf,
    pub bias: Option<DevBuf>,
    pub fmt: LinearFormat,
    pub n_out: usize,
    pub n_in: usize,
    pub lora: Vec<GpuLoraAdapter>,
}

impl GpuLinear {
    pub fn into_weights(mut self) -> DevBuf {
        self.free_tt_resident();
        let mut me = std::mem::ManuallyDrop::new(self);
        unsafe {
            let w = std::ptr::read(&me.w);
            std::ptr::drop_in_place(&mut me.bias);
            std::ptr::drop_in_place(&mut me.lora);
            w
        }
    }

    pub fn free_tt_resident(&mut self) {
        if let LinearFormat::TtResident(handle) = self.fmt {
            rad_tenstorrent::resident::free_linear(handle);
            self.fmt = LinearFormat::F32;
        }
    }
}

impl Drop for GpuLinear {
    fn drop(&mut self) {
        self.free_tt_resident();
    }
}

struct LoraScratch {
    d_h: Option<DevBuf>,
    d_dy: Option<DevBuf>,
}

static LORA_SCRATCH: OnceLock<Mutex<LoraScratch>> = OnceLock::new();

fn lora_scratch() -> &'static Mutex<LoraScratch> {
    LORA_SCRATCH.get_or_init(|| Mutex::new(LoraScratch { d_h: None, d_dy: None }))
}

unsafe fn gemm_f32_safe(
    stream: HipStream,
    w: *const f32,
    x: *const f32,
    y: *mut f32,
    n: usize,
    k: usize,
    b: usize,
) -> i32 {
    if b == 1 {
        return ops::rad_gemv_f32(stream, w, x, y, n as i32, k as i32);
    }
    if n == 128 && b <= 64 && k >= 1024 {
        for r in 0..b {
            let rc = ops::rad_gemv_f32(stream, w, x.add(r * k), y.add(r * n), n as i32, k as i32);
            if rc != 0 {
                return rc;
            }
        }
        return 0;
    }
    ops::rad_gemm_f32(stream, w, x, y, n as i32, k as i32, b as i32)
}

impl GpuLinear {
    pub fn from_f32_rows(w_f32: &[f32], n_out: usize, n_in: usize) -> Result<Self> {
        if w_f32.len() < n_out * n_in {
            anyhow::bail!("from_f32_rows buffer too small: {} < {}", w_f32.len(), n_out * n_in);
        }
        if (n_in & 31) == 0 && n_in >= 64 {
            let n_blk = n_in / 32;
            let mut q8 = vec![0u8; n_out * n_blk * 34];
            for r in 0..n_out {
                let row = &w_f32[r * n_in..(r + 1) * n_in];
                for b in 0..n_blk {
                    let mut arr = [0.0f32; 32];
                    arr.copy_from_slice(&row[b * 32..(b + 1) * 32]);
                    let off = (r * n_blk + b) * 34;
                    crate::weights::dequant::quantize_32_to_q8_0(&arr, &mut q8[off..off + 34]);
                }
            }
            let mut w = dev_alloc(q8.len())?;
            crate::weights::dev_copy_from(&mut w, &q8, None)?;
            return Ok(Self { w, bias: None, fmt: LinearFormat::Q8_0, n_out, n_in, lora: Vec::new() });
        }
        let w = crate::weights::upload_f32(&w_f32[..n_out * n_in])?;
        Ok(Self { w, bias: None, fmt: LinearFormat::F32, n_out, n_in, lora: Vec::new() })
    }

    pub fn with_lora(mut self, lora: Vec<GpuLoraAdapter>) -> Self {
        self.lora = lora;
        self
    }

    fn apply_lora_adapters(
        &self,
        stream: HipStream,
        x_f32: *const f32,
        y_f32: *mut f32,
        n_rows: usize,
        batch: usize,
    ) -> Result<()> {
        if self.lora.is_empty() || x_f32.is_null() || batch == 0 || n_rows == 0 {
            return Ok(());
        }
        const CHUNK_B: usize = 1024;
        let max_rank = self.lora.iter().map(|a| a.rank).max().unwrap_or(0);
        let chunk_cap = batch.min(CHUNK_B);
        let need_h = chunk_cap * max_rank * 4;
        let need_dy = chunk_cap * n_rows * 4;
        let mut sc = lora_scratch().lock().map_err(|_| anyhow::anyhow!("lora scratch lock poisoned"))?;
        if sc.d_h.as_ref().map(|b| b.len < need_h).unwrap_or(true) {
            sc.d_h = Some(dev_alloc(need_h.max(64))?);
        }
        if sc.d_dy.as_ref().map(|b| b.len < need_dy).unwrap_or(true) {
            sc.d_dy = Some(dev_alloc(need_dy.max(64))?);
        }
        let h_ptr = sc.d_h.as_ref().unwrap().ptr as *mut f32;
        let dy_ptr = sc.d_dy.as_ref().unwrap().ptr as *mut f32;
        for ad in &self.lora {
            let mut b0 = 0usize;
            while b0 < batch {
                let cb = (batch - b0).min(CHUNK_B);
                unsafe {
                    let xc = x_f32.add(b0 * self.n_in);
                    let yc = y_f32.add(b0 * n_rows);
                    let rc1 = gemm_f32_safe(stream, ad.a.ptr as *const f32, xc, h_ptr, ad.rank, self.n_in, cb);
                    if rc1 != 0 {
                        anyhow::bail!("GpuLinear lora A gemm failed rc={rc1}");
                    }
                    let rc2 = gemm_f32_safe(stream, ad.b.ptr as *const f32, h_ptr as *const f32, dy_ptr, n_rows, ad.rank, cb);
                    if rc2 != 0 {
                        anyhow::bail!("GpuLinear lora B gemm failed rc={rc2}");
                    }
                    let rc3 = ops::rad_vec_add(stream, yc as *const f32, dy_ptr as *const f32, yc, (cb * n_rows) as i32);
                    if rc3 != 0 {
                        anyhow::bail!("GpuLinear lora add failed rc={rc3}");
                    }
                }
                b0 += cb;
            }
        }
        Ok(())
    }

    pub fn matmul(
        &self,
        stream: HipStream,
        x_f32: *const f32,
        x_q8_scratch: *mut core::ffi::c_void,
        y_f32: *mut f32,
        batch: usize,
    ) -> Result<()> {
        let n = self.n_out as i32;
        let k = self.n_in as i32;
        let b = batch as i32;
        let rc = unsafe {
            match self.fmt {
                LinearFormat::Q1_0 => {
                    crate::arch::ops_ext::rad_llm_gemm_q1_0(stream, self.w.ptr as *const u8, x_f32, y_f32, n, k, b)
                }
                LinearFormat::Q2_0 => {
                    crate::arch::ops_ext::rad_llm_gemm_q2_0(stream, self.w.ptr as *const u8, x_f32, y_f32, n, k, b)
                }
                LinearFormat::Q4_0 => {
                    if b >= 64 && crate::arch::ops_ext::rad_llm_gemm_q4_f32_try(stream, self.w.ptr as *const u8, x_f32, y_f32, n, k, b) == 0 {
                        0
                    } else {
                        let qrc = ops::rad_quantize_q8_1(stream, x_f32, x_q8_scratch, k, b);
                        if qrc != 0 {
                            qrc
                        } else if b >= 8 {
                            ops::rad_gemm_q4_0_wmma(stream, self.w.ptr as *const u8, x_q8_scratch, y_f32, n, k, b)
                        } else {
                            ops::rad_gemm_q4_0_sudot4(stream, self.w.ptr as *const u8, x_q8_scratch, y_f32, n, k, b)
                        }
                    }
                }
                LinearFormat::Q8_0 => {
                    if b >= 64 && crate::arch::ops_ext::rad_llm_gemm_q8_f32_try(stream, self.w.ptr as *const u8, x_f32, y_f32, n, k, b) == 0 {
                        0
                    } else {
                        let qrc = ops::rad_quantize_q8_1(stream, x_f32, x_q8_scratch, k, b);
                        if qrc != 0 {
                            qrc
                        } else {
                            ops::rad_gemm_q8_0_sudot4(stream, self.w.ptr as *const u8, x_q8_scratch, y_f32, n, k, b)
                        }
                    }
                }
                LinearFormat::Exl3I8(bits) => {
                    crate::arch::ops_ext::rad_llm_gemm_exl3_i8(stream, self.w.ptr as *const u8, x_f32, y_f32, n, k, b, bits as i32)
                }
                LinearFormat::Bf16 => {
                    if b == 1 {
                        ops::rad_gemv_bf16(stream, self.w.ptr as *const u16, x_f32, y_f32, n, k)
                    } else {
                        ops::rad_gemm_bf16(stream, self.w.ptr as *const u16, x_f32, y_f32, n, k, b)
                    }
                }
                LinearFormat::F32 => {
                    if b == 1 {
                        ops::rad_gemv_f32(stream, self.w.ptr as *const f32, x_f32, y_f32, n, k)
                    } else {
                        ops::rad_gemm_f32(stream, self.w.ptr as *const f32, x_f32, y_f32, n, k, b)
                    }
                }
                LinearFormat::TtResident(handle) => {
                    if rad_tenstorrent::resident::matmul_resident(x_f32, handle, y_f32, batch, self.n_in, self.n_out) {
                        0
                    } else {
                        -1
                    }
                }
            }
        };
        if rc != 0 {
            anyhow::bail!("GpuLinear::matmul failed rc={rc} fmt={:?} n={n} k={k} b={b}", self.fmt);
        }
        if let Some(ref bias) = self.bias {
            let brc = unsafe {
                crate::arch::ops_ext::rad_llm_add_bias(stream, y_f32, bias.ptr as *const f32, n, b)
            };
            if brc != 0 {
                anyhow::bail!("GpuLinear bias add failed rc={brc}");
            }
        }
        self.apply_lora_adapters(stream, x_f32, y_f32, self.n_out, batch)?;
        Ok(())
    }

    pub fn matmul_prequant(
        &self,
        stream: HipStream,
        x_q8: *const core::ffi::c_void,
        x_f32: *const f32,
        y_f32: *mut f32,
        batch: usize,
    ) -> Result<()> {
        self.matmul_prequant_rows(stream, x_q8, x_f32, y_f32, batch, self.n_out)
    }

    pub fn matmul_prequant_rows(
        &self,
        stream: HipStream,
        x_q8: *const core::ffi::c_void,
        x_f32: *const f32,
        y_f32: *mut f32,
        batch: usize,
        n_rows: usize,
    ) -> Result<()> {
        let n = n_rows.min(self.n_out) as i32;
        let k = self.n_in as i32;
        let b = batch as i32;
        let rc = unsafe {
            match self.fmt {
                LinearFormat::Q1_0 => {
                    crate::arch::ops_ext::rad_llm_gemm_q1_0(stream, self.w.ptr as *const u8, x_f32, y_f32, n, k, b)
                }
                LinearFormat::Q2_0 => {
                    crate::arch::ops_ext::rad_llm_gemm_q2_0(stream, self.w.ptr as *const u8, x_f32, y_f32, n, k, b)
                }
                LinearFormat::Q4_0 => {
                    if b >= 8 {
                        ops::rad_gemm_q4_0_wmma(stream, self.w.ptr as *const u8, x_q8, y_f32, n, k, b)
                    } else {
                        ops::rad_gemm_q4_0_sudot4(stream, self.w.ptr as *const u8, x_q8, y_f32, n, k, b)
                    }
                }
                LinearFormat::Q8_0 => {
                    ops::rad_gemm_q8_0_sudot4(stream, self.w.ptr as *const u8, x_q8, y_f32, n, k, b)
                }
                LinearFormat::Exl3I8(bits) => {
                    crate::arch::ops_ext::rad_llm_gemm_exl3_i8(stream, self.w.ptr as *const u8, x_f32, y_f32, n, k, b, bits as i32)
                }
                LinearFormat::Bf16 => {
                    if b == 1 {
                        ops::rad_gemv_bf16(stream, self.w.ptr as *const u16, x_f32, y_f32, n, k)
                    } else {
                        ops::rad_gemm_bf16(stream, self.w.ptr as *const u16, x_f32, y_f32, n, k, b)
                    }
                }
                LinearFormat::F32 => {
                    if b == 1 {
                        ops::rad_gemv_f32(stream, self.w.ptr as *const f32, x_f32, y_f32, n, k)
                    } else {
                        ops::rad_gemm_f32(stream, self.w.ptr as *const f32, x_f32, y_f32, n, k, b)
                    }
                }
                LinearFormat::TtResident(handle) => {
                    if rad_tenstorrent::resident::matmul_resident(x_f32, handle, y_f32, batch, self.n_in, n_rows.min(self.n_out)) {
                        0
                    } else {
                        -1
                    }
                }
            }
        };
        if rc != 0 {
            anyhow::bail!("GpuLinear::matmul_prequant failed rc={rc}");
        }
        if let Some(ref bias) = self.bias {
            let brc = unsafe {
                crate::arch::ops_ext::rad_llm_add_bias(stream, y_f32, bias.ptr as *const f32, n, b)
            };
            if brc != 0 {
                anyhow::bail!("GpuLinear bias add failed rc={brc}");
            }
        }
        self.apply_lora_adapters(stream, x_f32, y_f32, n_rows.min(self.n_out), batch)?;
        Ok(())
    }
}
