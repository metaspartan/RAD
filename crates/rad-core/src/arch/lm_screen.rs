use anyhow::Result;
use crate::arch::ops_ext;
use crate::arch::standard::StandardLlm;
use crate::ops;
use crate::weights::{dev_copy_to_host, LinearFormat};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HeadXSource {
    Cur,
    ProjOut,
    NormBuf,
    RotBuf,
}

pub(crate) fn select_head_x_source(
    skip_out_norm: bool,
    from_proj: bool,
    rot_lm_head: bool,
    has_hadamard: bool,
) -> HeadXSource {
    if rot_lm_head && has_hadamard {
        HeadXSource::RotBuf
    } else if skip_out_norm {
        if from_proj { HeadXSource::ProjOut } else { HeadXSource::Cur }
    } else {
        HeadXSource::NormBuf
    }
}

pub(crate) fn same_sample_cfg(
    a: Option<(f32, i32, f32, f32, u64)>,
    c: Option<(f32, i32, f32, f32, u64)>,
) -> bool {
    match (a, c) {
        (None, None) => true,
        (Some((t1, k1, p1, m1, s1)), Some((t2, k2, p2, m2, s2))) => {
            t1.to_bits() == t2.to_bits()
                && k1 == k2
                && p1.to_bits() == p2.to_bits()
                && m1.to_bits() == m2.to_bits()
                && s1 == s2
        }
        _ => false,
    }
}

pub(crate) fn all_sample_cfgs_uniform(cfgs: &[Option<(f32, i32, f32, f32, u64)>]) -> bool {
    cfgs.windows(2).all(|w| same_sample_cfg(w[0], w[1]))
}

impl StandardLlm {
    pub fn tok_embd_ptr(&self) -> usize {
        self.tok_embd.ptr as usize
    }

    pub fn lm_head_topk64_dev(
        &mut self,
        hidden_f32: *const f32,
        n_rows: usize,
    ) -> Result<(Vec<f32>, Vec<i32>)> {
        self.ensure_tree_state(n_rows.max(64))?;
        let s = self.stream;
        let vocab = self.cfg.vocab_size;
        let logits_ptr = self.tree_state.as_ref().unwrap().d_tree_logits.ptr as *mut f32;
        if let Some(ref head) = self.lm_head {
            head.matmul(s, hidden_f32, self.xq_buf.ptr, logits_ptr, n_rows)?;
        } else {
            let n_embd = self.cfg.n_embd as i32;
            match self.tok_embd_fmt {
                8 => unsafe {
                    ops::rad_quantize_q8_1(s, hidden_f32, self.xq_buf.ptr, n_embd, n_rows as i32);
                    ops::rad_gemm_q8_0_sudot4(s, self.tok_embd.ptr as *const u8, self.xq_buf.ptr, logits_ptr, vocab as i32, n_embd, n_rows as i32);
                },
                2 => unsafe {
                    ops::rad_quantize_q8_1(s, hidden_f32, self.xq_buf.ptr, n_embd, n_rows as i32);
                    ops::rad_gemm_q4_0_sudot4(s, self.tok_embd.ptr as *const u8, self.xq_buf.ptr, logits_ptr, vocab as i32, n_embd, n_rows as i32);
                },
                30 => unsafe {
                    ops::rad_gemm_bf16(s, self.tok_embd.ptr as *const u16, hidden_f32, logits_ptr, vocab as i32, n_embd, n_rows as i32);
                },
                _ => unsafe {
                    ops::rad_gemm_f32(s, self.tok_embd.ptr as *const f32, hidden_f32, logits_ptr, vocab as i32, n_embd, n_rows as i32);
                },
            }
        }
        let st = self.tree_state.as_ref().unwrap();
        unsafe {
            ops_ext::rad_llm_topk64_rows(
                s,
                logits_ptr as *const f32,
                st.d_topk_vals.ptr as *mut f32,
                st.d_topk_ids.ptr as *mut i32,
                vocab as i32,
                n_rows as i32,
            );
            rad_hip::hipStreamSynchronize(s);
        }
        let mut vals = vec![0.0f32; n_rows * 64];
        let mut ids = vec![0i32; n_rows * 64];
        let vb = unsafe { std::slice::from_raw_parts_mut(vals.as_mut_ptr() as *mut u8, vals.len() * 4) };
        let ib = unsafe { std::slice::from_raw_parts_mut(ids.as_mut_ptr() as *mut u8, ids.len() * 4) };
        dev_copy_to_host(&st.d_topk_vals, vb)?;
        dev_copy_to_host(&st.d_topk_ids, ib)?;
        Ok((vals, ids))
    }

    pub fn try_lm_head_screen_topk16_on(
        &self,
        s: rad_hip::HipStream,
        hidden_f32: *const f32,
        xq_scratch: *mut std::ffi::c_void,
        n_rows: usize,
        d_ids_out: *mut i32,
        d_vals_out: *mut f32,
    ) -> bool {
        self.try_lm_head_screen_topk16_sub_on(s, hidden_f32, xq_scratch, n_rows, 0, 0, d_ids_out, d_vals_out)
    }

    pub fn try_lm_head_screen_topk16_sub_prequant_on(
        &self,
        s: rad_hip::HipStream,
        hidden_f32: *const f32,
        xq_prequant: *const std::ffi::c_void,
        n_rows: usize,
        use_subset: i32,
        n_sub: usize,
        d_ids_out: *mut i32,
        d_vals_out: *mut f32,
    ) -> bool {
        if !self.can_screen_lm_head(n_rows) {
            return false;
        }
        let head = match self.lm_head.as_ref() {
            Some(h) => h,
            None => return false,
        };
        let w_fmt = match self.lm_head_screen_fmt() {
            Some(f) => f,
            None => return false,
        };
        let xq_p = if cfg!(target_os = "macos") {
            std::ptr::null()
        } else {
            xq_prequant
        };
        unsafe {
            ops_ext::rad_llm_lm_head_screen_sample(
                s,
                head.w.ptr as *const u8,
                w_fmt,
                xq_p,
                hidden_f32,
                self.cfg.vocab_size as i32,
                self.cfg.n_embd as i32,
                n_rows as i32,
                use_subset,
                n_sub as i32,
                0.0,
                0.0,
                -16,
                1.0,
                0.0,
                0,
                d_ids_out,
                d_vals_out,
            ) == 0
        }
    }

    pub fn try_lm_head_screen_topk16_sub_on(
        &self,
        s: rad_hip::HipStream,
        hidden_f32: *const f32,
        xq_scratch: *mut std::ffi::c_void,
        n_rows: usize,
        use_subset: i32,
        n_sub: usize,
        d_ids_out: *mut i32,
        d_vals_out: *mut f32,
    ) -> bool {
        if !self.can_screen_lm_head(n_rows) {
            return false;
        }
        let head = match self.lm_head.as_ref() {
            Some(h) => h,
            None => return false,
        };
        let w_fmt = match self.lm_head_screen_fmt() {
            Some(f) => f,
            None => return false,
        };
        let xq_p = if cfg!(target_os = "macos") {
            std::ptr::null()
        } else {
            unsafe { ops::rad_quantize_q8_1(s, hidden_f32, xq_scratch, self.cfg.n_embd as i32, n_rows as i32); }
            xq_scratch as *const std::ffi::c_void
        };
        unsafe {
            ops_ext::rad_llm_lm_head_screen_sample(
                s,
                head.w.ptr as *const u8,
                w_fmt,
                xq_p,
                hidden_f32,
                self.cfg.vocab_size as i32,
                self.cfg.n_embd as i32,
                n_rows as i32,
                use_subset,
                n_sub as i32,
                0.0,
                0.0,
                -16,
                1.0,
                0.0,
                0,
                d_ids_out,
                d_vals_out,
            ) == 0
        }
    }

    pub fn try_lm_head_screen_sample_rows(
        &mut self,
        hidden_f32: *const f32,
        n_rows: usize,
        sample_cfg: Option<(f32, i32, f32, f32, u64)>,
    ) -> Result<Option<Vec<i32>>> {
        self.try_lm_head_screen_sample_rows_sub(hidden_f32, n_rows, 0, 0, sample_cfg)
    }

    pub fn try_lm_head_screen_sample_rows_sub(
        &mut self,
        hidden_f32: *const f32,
        n_rows: usize,
        use_subset: i32,
        n_sub: usize,
        sample_cfg: Option<(f32, i32, f32, f32, u64)>,
    ) -> Result<Option<Vec<i32>>> {
        if !self.can_screen_lm_head(n_rows) {
            return Ok(None);
        }
        self.ensure_tree_state(n_rows.max(16))?;
        let head = match self.lm_head.as_ref() {
            Some(h) => h,
            None => return Ok(None),
        };
        let s = self.stream;
        let xq_p = if cfg!(target_os = "macos") {
            std::ptr::null()
        } else {
            unsafe { ops::rad_quantize_q8_1(s, hidden_f32, self.xq_buf.ptr, self.cfg.n_embd as i32, n_rows as i32); }
            self.xq_buf.ptr as *const std::ffi::c_void
        };
        let w_fmt = match self.lm_head_screen_fmt() {
            Some(f) => f,
            None => return Ok(None),
        };
        let (temp, top_k, top_p, min_p, seed) = sample_cfg.unwrap_or((0.0, 0, 1.0, 0.0, 0));
        let st = self.tree_state.as_ref().unwrap();
        let ok = unsafe {
            ops_ext::rad_llm_lm_head_screen_sample(
                s,
                head.w.ptr as *const u8,
                w_fmt,
                xq_p,
                hidden_f32,
                self.cfg.vocab_size as i32,
                self.cfg.n_embd as i32,
                n_rows as i32,
                use_subset,
                n_sub as i32,
                self.cfg.final_logit_softcap,
                temp,
                top_k,
                top_p,
                min_p,
                seed,
                st.d_out_toks.ptr as *mut i32,
                std::ptr::null_mut(),
            ) == 0
        };
        if !ok {
            return Ok(None);
        }
        unsafe { rad_hip::hipStreamSynchronize(s); }
        let mut toks = vec![0i32; n_rows];
        let raw = unsafe { std::slice::from_raw_parts_mut(toks.as_mut_ptr() as *mut u8, n_rows * 4) };
        dev_copy_to_host(&st.d_out_toks, raw)?;
        Ok(Some(toks))
    }

    pub(super) fn prewarm_q2u_lm_head(&self) {
        if !self.can_screen_lm_head(1) {
            return;
        }
        let w_fmt = match self.lm_head_screen_fmt() {
            Some(f) => f,
            None => return,
        };
        if let Some(ref head) = self.lm_head {
            unsafe {
                let _ = ops_ext::rad_llm_lm_head_screen_sample(
                    self.stream,
                    head.w.ptr as *const u8,
                    w_fmt,
                    std::ptr::null(),
                    std::ptr::null(),
                    self.cfg.vocab_size as i32,
                    self.cfg.n_embd as i32,
                    0,
                    0,
                    0,
                    0.0,
                    0.0,
                    0,
                    1.0,
                    0.0,
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                );
                rad_hip::hipStreamSynchronize(self.stream);
            }
        }
    }

    pub(crate) fn lm_head_screen_fmt(&self) -> Option<i32> {
        let h = self.lm_head.as_ref()?;
        if h.bias.is_some() {
            return None;
        }
        match h.fmt {
            LinearFormat::Q8_0 => Some(8),
            LinearFormat::Q4_0 if !cfg!(target_os = "macos") => Some(4),
            _ => None,
        }
    }

    pub fn can_screen_lm_head(&self, b: usize) -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let en = *ENABLED.get_or_init(|| std::env::var("RAD_SCREEN_LM_HEAD").map(|v| v != "0").unwrap_or(true));
        let max_screen_b = 1024;
        if !en || b == 0 || b > max_screen_b || self.cfg.vocab_size < 65536 || (self.cfg.n_embd & 31) != 0 {
            return false;
        }
        self.lm_head_screen_fmt().is_some()
    }

    pub fn pack_q2u_draft_subset(&self, d_sub_ids: *const i32, n_sub: usize, start_idx: usize) -> Result<bool> {
        if !self.can_screen_lm_head(1) {
            return Ok(false);
        }
        if let Some(ref head) = self.lm_head {
            let rc = unsafe {
                ops_ext::rad_llm_q2u_subset_pack(
                    self.stream,
                    head.w.ptr as *const u8,
                    self.cfg.vocab_size as i32,
                    self.cfg.n_embd as i32,
                    d_sub_ids,
                    n_sub as i32,
                    start_idx as i32,
                )
            };
            return Ok(rc == 0);
        }
        Ok(false)
    }

    pub(super) fn materialize_logits_if_screened(&mut self) -> Result<()> {
        if !self.logits_screened {
            return Ok(());
        }
        let s = self.stream;
        let last_ptr = unsafe { (self.cur.ptr as *const f32).add(self.last_head_idx * self.cfg.n_embd) };
        let base_norm_ptr = if self.hc.as_ref().map(|h| h.out_norm.is_some()).unwrap_or(false) {
            last_ptr
        } else {
            self.norm_buf.ptr as *const f32
        };
        let head_x_ptr = if self.rot_lm_head && self.hadamard.is_some() {
            self.rot_buf.ptr as *const f32
        } else {
            base_norm_ptr
        };
        if let Some(ref head) = self.lm_head {
            head.matmul(s, head_x_ptr, self.xq_buf.ptr, self.logits_buf.ptr as *mut f32, 1)?;
            unsafe { rad_hip::hipStreamSynchronize(s) };
        }
        self.logits_screened = false;
        Ok(())
    }

    pub(super) fn verify_head_x_ptr(&self) -> *const f32 {
        let skip_out_norm = self.hc.as_ref().map(|h| h.out_norm.is_some()).unwrap_or(false);
        match select_head_x_source(skip_out_norm, false, self.rot_lm_head, self.hadamard.is_some()) {
            HeadXSource::Cur => self.cur.ptr as *const f32,
            HeadXSource::ProjOut => self.proj_out.ptr as *const f32,
            HeadXSource::NormBuf => self.norm_buf.ptr as *const f32,
            HeadXSource::RotBuf => self.rot_buf.ptr as *const f32,
        }
    }

    pub(super) fn try_screen_verify_sample(
        &self,
        s: rad_hip::HipStream,
        b: usize,
        sample_cfg: Option<(f32, i32, f32, f32, u64)>,
        d_out_toks: *mut i32,
    ) -> bool {
        if !self.can_screen_lm_head(b) {
            return false;
        }
        let head = match self.lm_head.as_ref() {
            Some(h) => h,
            None => return false,
        };
        let w_fmt = match self.lm_head_screen_fmt() {
            Some(f) => f,
            None => return false,
        };
        let (temp, top_k, top_p, min_p, seed) = sample_cfg.unwrap_or((0.0, 0, 1.0, 0.0, 0));
        let head_x_ptr = self.verify_head_x_ptr();
        unsafe {
            ops_ext::rad_llm_lm_head_screen_sample(
                s,
                head.w.ptr as *const u8,
                w_fmt,
                self.xq_buf.ptr,
                head_x_ptr,
                self.cfg.vocab_size as i32,
                self.cfg.n_embd as i32,
                b as i32,
                0,
                0,
                self.cfg.final_logit_softcap,
                temp,
                top_k,
                top_p,
                min_p,
                seed,
                d_out_toks,
                std::ptr::null_mut(),
            ) == 0
        }
    }

    pub fn lm_head_screen_draft_into_dev(
        &self,
        hidden_f32: *const f32,
        prequant_xq: Option<*const std::ffi::c_void>,
        d_tok_out: *mut i32,
        d_conf_out: *mut f32,
        sample_cfg: Option<(f32, i32, f32, f32, u64)>,
        use_subset: i32,
        n_sub: usize,
    ) -> bool {
        if !self.can_screen_lm_head(1) {
            return false;
        }
        let head = match self.lm_head.as_ref() {
            Some(h) => h,
            None => return false,
        };
        let s = self.stream;
        let xq_p = match prequant_xq {
            Some(p) => p,
            None => {
                unsafe { ops::rad_quantize_q8_1(s, hidden_f32, self.xq_buf.ptr, self.cfg.n_embd as i32, 1); }
                self.xq_buf.ptr as *const std::ffi::c_void
            }
        };
        let w_fmt = match self.lm_head_screen_fmt() {
            Some(f) => f,
            None => return false,
        };
        let (temp, top_k, top_p, min_p, seed) = sample_cfg.unwrap_or((0.0, 0, 1.0, 0.0, 0));
        unsafe {
            ops_ext::rad_llm_lm_head_screen_sample(
                s,
                head.w.ptr as *const u8,
                w_fmt,
                xq_p,
                hidden_f32,
                self.cfg.vocab_size as i32,
                self.cfg.n_embd as i32,
                1,
                use_subset,
                n_sub as i32,
                self.cfg.final_logit_softcap,
                temp,
                top_k,
                top_p,
                min_p,
                seed,
                d_tok_out,
                d_conf_out,
            ) == 0
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_screen_verify_multi_users(
        &self,
        s: rad_hip::HipStream,
        head_x_ptr: *const f32,
        head_q8_ready: bool,
        offsets: &[usize],
        lengths: &[usize],
        sample_cfgs: &[Option<(f32, i32, f32, f32, u64)>],
        b: usize,
        d_out_ptr: *mut i32,
    ) -> bool {
        if !self.can_screen_lm_head(1) {
            return false;
        }
        let head = match self.lm_head.as_ref() {
            Some(h) => h,
            None => return false,
        };
        let w_fmt = match self.lm_head_screen_fmt() {
            Some(f) => f,
            None => return false,
        };
        let vocab = self.cfg.vocab_size as i32;
        let n_embd = self.cfg.n_embd;
        let n_embd_i = n_embd as i32;
        let max_ch = if b >= 17 { 64usize } else { 16usize };
        let uniform = all_sample_cfgs_uniform(sample_cfgs);
        if uniform {
            let (temp, top_k, top_p, min_p, seed0) = sample_cfgs[0].unwrap_or((0.0, 0, 1.0, 0.0, 0));
            let mut r_off = 0usize;
            while r_off < b {
                let take = (b - r_off).min(max_ch);
                let row_x = unsafe { head_x_ptr.add(r_off * n_embd) };
                let xq_p = if cfg!(target_os = "macos") {
                    std::ptr::null()
                } else if head_q8_ready && r_off == 0 && take == b {
                    self.xq_buf.ptr as *const core::ffi::c_void
                } else {
                    unsafe { ops::rad_quantize_q8_1(s, row_x, self.xq_buf.ptr, n_embd_i, take as i32); }
                    self.xq_buf.ptr as *const core::ffi::c_void
                };
                let row_seed = seed0 ^ ((r_off as u64).wrapping_mul(0x9e3779b97f4a7c15));
                let rc = unsafe {
                    ops_ext::rad_llm_lm_head_screen_sample(
                        s, head.w.ptr as *const u8, w_fmt, xq_p, row_x,
                        vocab, n_embd_i, take as i32, 0, 0,
                        self.cfg.final_logit_softcap, temp, top_k, top_p, min_p, row_seed,
                        d_out_ptr.add(r_off), std::ptr::null_mut(),
                    )
                };
                if rc != 0 { return false; }
                r_off += take;
            }
            return true;
        }
        if !cfg!(target_os = "macos") && b <= max_ch {
            if !head_q8_ready {
                unsafe { ops::rad_quantize_q8_1(s, head_x_ptr, self.xq_buf.ptr, n_embd_i, b as i32); }
            }
            let xq_p = self.xq_buf.ptr as *const core::ffi::c_void;
            let base_ok = unsafe {
                ops_ext::rad_llm_lm_head_screen_sample(
                    s, head.w.ptr as *const u8, w_fmt, xq_p, head_x_ptr,
                    vocab, n_embd_i, b as i32, 0, 0,
                    self.cfg.final_logit_softcap, 0.0, 0, 1.0, 0.0, 0,
                    d_out_ptr, std::ptr::null_mut(),
                ) == 0
            };
            if base_ok {
                let mut ok = true;
                for u in 0..offsets.len() {
                    if let Some((temp, top_k, top_p, min_p, seed)) = sample_cfgs[u] {
                        if temp > 1e-5 {
                            let off = offsets[u];
                            let ku = lengths[u];
                            let rc = unsafe {
                                ops_ext::rad_llm_lm_head_screen_sample(
                                    s, head.w.ptr as *const u8, w_fmt, xq_p, std::ptr::null(),
                                    vocab, n_embd_i, ku as i32, -1, off as i32,
                                    self.cfg.final_logit_softcap, temp, top_k, top_p, min_p, seed,
                                    d_out_ptr.add(off), std::ptr::null_mut(),
                                )
                            };
                            if rc != 0 { ok = false; break; }
                        }
                    }
                }
                if ok { return true; }
            }
        }
        if lengths.iter().all(|&l| l <= max_ch) {
            for u in 0..offsets.len() {
                let off = offsets[u];
                let ku = lengths[u];
                let (temp, top_k, top_p, min_p, seed) = sample_cfgs[u].unwrap_or((0.0, 0, 1.0, 0.0, 0));
                let row_x = unsafe { head_x_ptr.add(off * n_embd) };
                let xq_p = if cfg!(target_os = "macos") {
                    std::ptr::null()
                } else {
                    unsafe { ops::rad_quantize_q8_1(s, row_x, self.xq_buf.ptr, n_embd_i, ku as i32); }
                    self.xq_buf.ptr as *const core::ffi::c_void
                };
                let rc = unsafe {
                    ops_ext::rad_llm_lm_head_screen_sample(
                        s, head.w.ptr as *const u8, w_fmt, xq_p, row_x,
                        vocab, n_embd_i, ku as i32, 0, 0,
                        self.cfg.final_logit_softcap, temp, top_k, top_p, min_p, seed,
                        d_out_ptr.add(off), std::ptr::null_mut(),
                    )
                };
                if rc != 0 { return false; }
            }
            return true;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_cfg_uniformity_respects_distinct_seeds_and_params() {
        let a = Some((0.7f32, 40i32, 0.95f32, 0.05f32, 1001u64));
        let b = Some((0.7f32, 40i32, 0.95f32, 0.05f32, 1002u64));
        assert!(same_sample_cfg(a, a));
        assert!(same_sample_cfg(None, None));
        assert!(!same_sample_cfg(a, b));
        assert!(!same_sample_cfg(a, None));
        assert!(!same_sample_cfg(a, Some((0.8f32, 40i32, 0.95f32, 0.05f32, 1001u64))));
        assert!(!same_sample_cfg(a, Some((0.7f32, 20i32, 0.95f32, 0.05f32, 1001u64))));
        assert!(!same_sample_cfg(a, Some((0.7f32, 40i32, 0.90f32, 0.05f32, 1001u64))));
        assert!(!same_sample_cfg(a, Some((0.7f32, 40i32, 0.95f32, 0.10f32, 1001u64))));
        assert!(all_sample_cfgs_uniform(&[None, None, None]));
        assert!(all_sample_cfgs_uniform(&[a, a]));
        assert!(!all_sample_cfgs_uniform(&[a, b]));
        assert!(!all_sample_cfgs_uniform(&[None, a]));
    }

    #[test]
    fn head_x_source_handles_proj_out_skip_norm_and_hadamard() {
        assert_eq!(select_head_x_source(false, false, false, false), HeadXSource::NormBuf);
        assert_eq!(select_head_x_source(false, true, false, false), HeadXSource::NormBuf);
        assert_eq!(select_head_x_source(true, false, false, false), HeadXSource::Cur);
        assert_eq!(select_head_x_source(true, true, false, false), HeadXSource::ProjOut);
        assert_eq!(select_head_x_source(true, true, true, false), HeadXSource::ProjOut);
        assert_eq!(select_head_x_source(true, true, true, true), HeadXSource::RotBuf);
        assert_eq!(select_head_x_source(false, false, true, true), HeadXSource::RotBuf);
    }
}
