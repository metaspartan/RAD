use anyhow::Result;
use rad_hip::{DevBuf, HipStream};
use crate::ops;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearFormat {
    Q1_0,
    Q2_0,
    Q4_0,
    Q8_0,
    Exl3I8(u8),
    Bf16,
    F32,
}

pub struct GpuLinear {
    pub w: DevBuf,
    pub bias: Option<DevBuf>,
    pub fmt: LinearFormat,
    pub n_out: usize,
    pub n_in: usize,
}

impl GpuLinear {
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
                    let qrc = ops::rad_quantize_q8_1(stream, x_f32, x_q8_scratch, k, b);
                    if qrc != 0 {
                        qrc
                    } else if b >= 8 {
                        ops::rad_gemm_q4_0_wmma(stream, self.w.ptr as *const u8, x_q8_scratch, y_f32, n, k, b)
                    } else {
                        ops::rad_gemm_q4_0_sudot4(stream, self.w.ptr as *const u8, x_q8_scratch, y_f32, n, k, b)
                    }
                }
                LinearFormat::Q8_0 => {
                    let qrc = ops::rad_quantize_q8_1(stream, x_f32, x_q8_scratch, k, b);
                    if qrc != 0 {
                        qrc
                    } else {
                        ops::rad_gemm_q8_0_sudot4(stream, self.w.ptr as *const u8, x_q8_scratch, y_f32, n, k, b)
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
        Ok(())
    }
}
