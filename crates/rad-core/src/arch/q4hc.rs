use anyhow::Result;
use rad_hip::{DevBuf, HipStream};
use crate::arch::config::LlmConfig;
use crate::arch::ops_ext;
use crate::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, GpuLinear, LinearFormat, WeightSource};

pub struct HcSubLayer {
    pub norm: DevBuf,
    pub down: GpuLinear,
    pub up: GpuLinear,
    pub inject: Vec<f32>,
}

pub struct HcLayerPair {
    pub attn: HcSubLayer,
    pub ffn: HcSubLayer,
}

pub struct HcState {
    pub hc_mult: usize,
    pub n_embd: usize,
    pub hc_dim: usize,
    pub layers: Vec<HcLayerPair>,
    pub out_norm: Option<DevBuf>,
    pub out_down: Option<GpuLinear>,
    pub out_up: Option<GpuLinear>,
    pub streams: DevBuf,
    pub norm_buf: DevBuf,
    pub low_buf: DevBuf,
    pub mix_buf: DevBuf,
}

impl HcState {
    pub fn try_load(
        src: &WeightSource,
        cfg: &LlmConfig,
        lin_fmt: LinearFormat,
        max_batch: usize,
    ) -> Result<Option<Self>> {
        if cfg.hc_mult <= 1 || !src.has_tensor("blk.0.hc_attn_norm.weight") {
            return Ok(None);
        }
        let hc_mult = cfg.hc_mult;
        let n_embd = cfg.n_embd;
        let hc_dim = hc_mult * n_embd;
        let low_rank = cfg.hc_low_rank.max(320);
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let p = format!("blk.{i}");
            let attn = HcSubLayer {
                norm: src.load_f32_dev(&format!("{p}.hc_attn_norm.weight"))?,
                down: src.load_linear_gpu(&format!("{p}.hc_attn_down.weight"), None, lin_fmt)?,
                up: src.load_linear_gpu(&format!("{p}.hc_attn_up.weight"), None, lin_fmt)?,
                inject: src.load_f32(&format!("{p}.hc_attn_inject.weight"))?,
            };
            let ffn = HcSubLayer {
                norm: src.load_f32_dev(&format!("{p}.hc_ffn_norm.weight"))?,
                down: src.load_linear_gpu(&format!("{p}.hc_ffn_down.weight"), None, lin_fmt)?,
                up: src.load_linear_gpu(&format!("{p}.hc_ffn_up.weight"), None, lin_fmt)?,
                inject: src.load_f32(&format!("{p}.hc_ffn_inject.weight"))?,
            };
            layers.push(HcLayerPair { attn, ffn });
        }
        let out_norm = if src.has_tensor("output_hc_norm.weight") {
            Some(src.load_f32_dev("output_hc_norm.weight")?)
        } else {
            None
        };
        let out_down = if src.has_tensor("output_hc_down.weight") {
            Some(src.load_linear_gpu("output_hc_down.weight", None, lin_fmt)?)
        } else {
            None
        };
        let out_up = if src.has_tensor("output_hc_up.weight") {
            Some(src.load_linear_gpu("output_hc_up.weight", None, lin_fmt)?)
        } else {
            None
        };
        Ok(Some(Self {
            hc_mult,
            n_embd,
            hc_dim,
            layers,
            out_norm,
            out_down,
            out_up,
            streams: dev_alloc(max_batch * hc_dim * 4)?,
            norm_buf: dev_alloc(max_batch * hc_dim * 4)?,
            low_buf: dev_alloc(max_batch * low_rank * 4)?,
            mix_buf: dev_alloc(max_batch * hc_dim * 4)?,
        }))
    }

    pub fn init_from_embd(&mut self, s: HipStream, cur: &DevBuf, b: usize) -> Result<()> {
        unsafe { rad_hip::hipStreamSynchronize(s) };
        let mut h_in = vec![0.0f32; b * self.n_embd];
        let raw = unsafe { std::slice::from_raw_parts_mut(h_in.as_mut_ptr() as *mut u8, h_in.len() * 4) };
        dev_copy_to_host(cur, raw)?;
        let mut h_st = vec![0.0f32; b * self.hc_dim];
        for t in 0..b {
            let src = &h_in[t * self.n_embd..(t + 1) * self.n_embd];
            for m in 0..self.hc_mult {
                let off = t * self.hc_dim + m * self.n_embd;
                h_st[off..off + self.n_embd].copy_from_slice(src);
            }
        }
        let raw_st = unsafe { std::slice::from_raw_parts(h_st.as_ptr() as *const u8, h_st.len() * 4) };
        dev_copy_from(&mut self.streams, raw_st, Some(s))?;
        Ok(())
    }

    pub fn pre_sublayer(
        &self,
        s: HipStream,
        li: usize,
        is_ffn: bool,
        norm_out: &mut DevBuf,
        xq_ptr: *mut std::ffi::c_void,
        b: usize,
        rms_eps: f32,
        norm_offset: f32,
    ) -> Result<()> {
        let sub = if is_ffn { &self.layers[li].ffn } else { &self.layers[li].attn };
        unsafe {
            ops_ext::rad_llm_rmsnorm(
                s,
                self.streams.ptr as *const f32,
                sub.norm.ptr as *const f32,
                self.norm_buf.ptr as *mut f32,
                self.hc_dim as i32,
                b as i32,
                rms_eps,
                norm_offset,
            );
        }
        sub.down.matmul(s, self.norm_buf.ptr as *const f32, xq_ptr, self.low_buf.ptr as *mut f32, b)?;
        sub.up.matmul(s, self.low_buf.ptr as *const f32, xq_ptr, self.mix_buf.ptr as *mut f32, b)?;
        unsafe {
            ops_ext::rad_llm_res_add_batch(
                s,
                self.streams.ptr as *mut f32,
                self.mix_buf.ptr as *const f32,
                self.hc_dim as i32,
                b as i32,
            );
            rad_hip::hipStreamSynchronize(s);
        }
        let mut h_norm = vec![0.0f32; b * self.hc_dim];
        let rn = unsafe { std::slice::from_raw_parts_mut(h_norm.as_mut_ptr() as *mut u8, h_norm.len() * 4) };
        dev_copy_to_host(&self.norm_buf, rn)?;
        let mut h_out = vec![0.0f32; b * self.n_embd];
        let inv_m = 1.0f32 / (self.hc_mult as f32);
        for t in 0..b {
            let src = &h_norm[t * self.hc_dim..(t + 1) * self.hc_dim];
            let dst = &mut h_out[t * self.n_embd..(t + 1) * self.n_embd];
            for m in 0..self.hc_mult {
                let slice = &src[m * self.n_embd..(m + 1) * self.n_embd];
                for j in 0..self.n_embd {
                    dst[j] += slice[j] * inv_m;
                }
            }
        }
        let ro = unsafe { std::slice::from_raw_parts(h_out.as_ptr() as *const u8, h_out.len() * 4) };
        dev_copy_from(norm_out, ro, Some(s))?;
        Ok(())
    }

    pub fn post_sublayer(
        &mut self,
        s: HipStream,
        li: usize,
        is_ffn: bool,
        delta: &DevBuf,
        b: usize,
    ) -> Result<()> {
        let sub = if is_ffn { &self.layers[li].ffn } else { &self.layers[li].attn };
        unsafe { rad_hip::hipStreamSynchronize(s) };
        let mut h_st = vec![0.0f32; b * self.hc_dim];
        let mut h_norm = vec![0.0f32; b * self.hc_dim];
        let mut h_del = vec![0.0f32; b * self.n_embd];
        let rs = unsafe { std::slice::from_raw_parts_mut(h_st.as_mut_ptr() as *mut u8, h_st.len() * 4) };
        let rn = unsafe { std::slice::from_raw_parts_mut(h_norm.as_mut_ptr() as *mut u8, h_norm.len() * 4) };
        let rd = unsafe { std::slice::from_raw_parts_mut(h_del.as_mut_ptr() as *mut u8, h_del.len() * 4) };
        dev_copy_to_host(&self.streams, rs)?;
        dev_copy_to_host(&self.norm_buf, rn)?;
        dev_copy_to_host(delta, rd)?;
        let inj_len = sub.inject.len();
        for t in 0..b {
            let del = &h_del[t * self.n_embd..(t + 1) * self.n_embd];
            let nrm = &h_norm[t * self.hc_dim..(t + 1) * self.hc_dim];
            let st = &mut h_st[t * self.hc_dim..(t + 1) * self.hc_dim];
            for m in 0..self.hc_mult {
                let mut g = 0.0f32;
                if inj_len >= (m + 1) * self.hc_dim {
                    let w = &sub.inject[m * self.hc_dim..(m + 1) * self.hc_dim];
                    for j in 0..self.hc_dim {
                        g += w[j] * nrm[j];
                    }
                    g = 1.0 / (1.0 + (-g).exp());
                } else {
                    g = 1.0;
                }
                let dst = &mut st[m * self.n_embd..(m + 1) * self.n_embd];
                for j in 0..self.n_embd {
                    dst[j] += g * del[j];
                }
            }
        }
        let rs_out = unsafe { std::slice::from_raw_parts(h_st.as_ptr() as *const u8, h_st.len() * 4) };
        dev_copy_from(&mut self.streams, rs_out, Some(s))?;
        Ok(())
    }

    pub fn collapse_to_out(
        &self,
        s: HipStream,
        cur_out: &mut DevBuf,
        xq_ptr: *mut std::ffi::c_void,
        b: usize,
        rms_eps: f32,
        norm_offset: f32,
    ) -> Result<()> {
        if let (Some(on), Some(od), Some(ou)) = (&self.out_norm, &self.out_down, &self.out_up) {
            unsafe {
                ops_ext::rad_llm_rmsnorm(
                    s,
                    self.streams.ptr as *const f32,
                    on.ptr as *const f32,
                    self.norm_buf.ptr as *mut f32,
                    self.hc_dim as i32,
                    b as i32,
                    rms_eps,
                    norm_offset,
                );
            }
            od.matmul(s, self.norm_buf.ptr as *const f32, xq_ptr, self.low_buf.ptr as *mut f32, b)?;
            ou.matmul(s, self.low_buf.ptr as *const f32, xq_ptr, self.mix_buf.ptr as *mut f32, b)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(
                    s,
                    self.streams.ptr as *mut f32,
                    self.mix_buf.ptr as *const f32,
                    self.hc_dim as i32,
                    b as i32,
                );
            }
        }
        unsafe { rad_hip::hipStreamSynchronize(s) };
        let mut h_st = vec![0.0f32; b * self.hc_dim];
        let rs = unsafe { std::slice::from_raw_parts_mut(h_st.as_mut_ptr() as *mut u8, h_st.len() * 4) };
        dev_copy_to_host(&self.streams, rs)?;
        let mut h_out = vec![0.0f32; b * self.n_embd];
        let inv_m = 1.0f32 / (self.hc_mult as f32);
        for t in 0..b {
            let src = &h_st[t * self.hc_dim..(t + 1) * self.hc_dim];
            let dst = &mut h_out[t * self.n_embd..(t + 1) * self.n_embd];
            for m in 0..self.hc_mult {
                let sl = &src[m * self.n_embd..(m + 1) * self.n_embd];
                for j in 0..self.n_embd {
                    dst[j] += sl[j] * inv_m;
                }
            }
        }
        let ro = unsafe { std::slice::from_raw_parts(h_out.as_ptr() as *const u8, h_out.len() * 4) };
        dev_copy_from(cur_out, ro, Some(s))?;
        Ok(())
    }
}

pub fn apply_shared_expert_gate(
    s: HipStream,
    x_norm: &DevBuf,
    gate_w: &[f32],
    sh_out: &mut DevBuf,
    n_embd: usize,
    b: usize,
) -> Result<()> {
    unsafe { rad_hip::hipStreamSynchronize(s) };
    let mut hx = vec![0.0f32; b * n_embd];
    let mut hy = vec![0.0f32; b * n_embd];
    let rx = unsafe { std::slice::from_raw_parts_mut(hx.as_mut_ptr() as *mut u8, hx.len() * 4) };
    let ry = unsafe { std::slice::from_raw_parts_mut(hy.as_mut_ptr() as *mut u8, hy.len() * 4) };
    dev_copy_to_host(x_norm, rx)?;
    dev_copy_to_host(sh_out, ry)?;
    for t in 0..b {
        let mut dot = 0.0f32;
        let xr = &hx[t * n_embd..(t + 1) * n_embd];
        for j in 0..n_embd.min(gate_w.len()) {
            dot += xr[j] * gate_w[j];
        }
        let g = 1.0 / (1.0 + (-dot).exp());
        let yr = &mut hy[t * n_embd..(t + 1) * n_embd];
        for v in yr.iter_mut() {
            *v *= g;
        }
    }
    let ryo = unsafe { std::slice::from_raw_parts(hy.as_ptr() as *const u8, hy.len() * 4) };
    dev_copy_from(sh_out, ryo, Some(s))?;
    Ok(())
}
