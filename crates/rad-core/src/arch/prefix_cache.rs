use anyhow::Result;
use rad_hip::DevBuf;
use crate::arch::ops_ext;
use crate::arch::standard::{StandardLlm, StdAttn};
use crate::qwen_mtp::{MtpPrefixSnap, QwenMtpDrafter};
use crate::ubtree::{UBTreeDrafter, UbtPrefixSnap};
use crate::weights::{dev_alloc, dev_copy_to_host};

pub(super) struct PrefillDevCap {
    pub layer_ids: Vec<usize>,
    pub buf: DevBuf,
    pub cap_elems: usize,
    pub skip: usize,
    pub keep: usize,
    pub active: bool,
}

#[derive(Clone)]
pub struct StdPrefixSnap {
    pub tokens: Vec<i32>,
    pub kv_in_place: bool,
    pub kv_k: Vec<Vec<u8>>,
    pub kv_v: Vec<Vec<u8>>,
    pub conv_states: Vec<Option<Vec<u8>>>,
    pub gdn_ssm_states: Vec<Option<Vec<u8>>>,
    pub ple_prev_tokens: Vec<i32>,
    pub ple_conv_states: Vec<Vec<u8>>,
    pub last_hid_host: Vec<u8>,
    pub loop_kv_k: Vec<Vec<u8>>,
    pub loop_kv_v: Vec<Vec<u8>>,
    pub loop_conv: Vec<Option<Vec<u8>>>,
    pub loop_gdn: Vec<Option<Vec<u8>>>,
    pub qsa_k_raw: Vec<Vec<u8>>,
    pub qsa_k_pool: Vec<Vec<u8>>,
    pub qsa_k_pool_s: Vec<Vec<u8>>,
}

impl StandardLlm {
    pub fn estimate_prefix_snapshot_bytes(&self, n_tok: usize) -> usize {
        let n = n_tok.min(self.max_ctx);
        let (kb, vb) = Self::kv_layer_bytes(n, self.cfg.n_head_kv, self.cfg.head_dim, self.kv_tq_bits);
        let mut total = n * 4 + 4096;
        for i in 0..self.kv.len() {
            let is_rec = self
                .layers
                .get(i)
                .map(|l| matches!(l.attn, StdAttn::ShortConv(_) | StdAttn::Gdn(_)))
                .unwrap_or(false);
            if !is_rec {
                total = total.saturating_add(kb).saturating_add(vb);
            }
        }
        for c in &self.conv_states {
            if let Some(buf) = c {
                total = total.saturating_add(buf.len);
            }
        }
        for g in &self.gdn_ssm_states {
            if let Some(buf) = g {
                total = total.saturating_add(buf.len);
            }
        }
        if let Some(ref lp) = self.looped {
            let cl = lp.core_len();
            for slot in 0..lp.extra_kv.len() {
                let li = lp.core_start + (slot % cl);
                let is_rec = self
                    .layers
                    .get(li)
                    .map(|l| matches!(l.attn, StdAttn::ShortConv(_) | StdAttn::Gdn(_)))
                    .unwrap_or(false);
                if !is_rec {
                    total = total.saturating_add(kb).saturating_add(vb);
                }
            }
            for c in &lp.extra_conv {
                if let Some(buf) = c {
                    total = total.saturating_add(buf.len);
                }
            }
            for g in &lp.extra_gdn {
                if let Some(buf) = g {
                    total = total.saturating_add(buf.len);
                }
            }
        }
        if let Some(ref qsa) = self.qsa {
            let n_pools = n / qsa.kpool;
            let tail_n = n - n_pools * qsa.kpool;
            let per_layer = tail_n * qsa.idx_dim * 2 + n_pools * (qsa.idx_dim + 4);
            let n_qsa_layers = qsa.kv.iter().filter(|l| l.is_some()).count();
            total = total.saturating_add(per_layer.saturating_mul(n_qsa_layers));
        }
        total
    }

    pub fn save_prefix_snapshot(&self, tokens: &[i32], d_last_hid: *const f32) -> Result<StdPrefixSnap> {
        self.save_prefix_snapshot_ext(tokens, d_last_hid, false)
    }

    pub fn materialize_in_place_snapshot(&self, snap: &StdPrefixSnap) -> Result<StdPrefixSnap> {
        if self.tt_qwen4.is_some() || self.tt_muse().is_some() {
            anyhow::bail!("prefix snapshot unsupported on native tt engine");
        }
        if !snap.kv_in_place {
            return Ok(StdPrefixSnap {
                tokens: snap.tokens.clone(),
                kv_in_place: false,
                kv_k: snap.kv_k.clone(),
                kv_v: snap.kv_v.clone(),
                conv_states: snap.conv_states.clone(),
                gdn_ssm_states: snap.gdn_ssm_states.clone(),
                ple_prev_tokens: snap.ple_prev_tokens.clone(),
                ple_conv_states: snap.ple_conv_states.clone(),
                last_hid_host: snap.last_hid_host.clone(),
                loop_kv_k: snap.loop_kv_k.clone(),
                loop_kv_v: snap.loop_kv_v.clone(),
                loop_conv: snap.loop_conv.clone(),
                loop_gdn: snap.loop_gdn.clone(),
                qsa_k_raw: snap.qsa_k_raw.clone(),
                qsa_k_pool: snap.qsa_k_pool.clone(),
                qsa_k_pool_s: snap.qsa_k_pool_s.clone(),
            });
        }
        let n = snap.tokens.len();
        if n == 0 || n > self.max_ctx {
            anyhow::bail!("in-place snapshot out of range for gpu ctx");
        }
        let (kb, vb) = Self::kv_layer_bytes(n, self.cfg.n_head_kv, self.cfg.head_dim, self.kv_tq_bits);
        unsafe {
            rad_hip::hipStreamSynchronize(self.stream);
        }
        let mut kv_k = Vec::with_capacity(self.kv.len());
        let mut kv_v = Vec::with_capacity(self.kv.len());
        for (i, layer_kv) in self.kv.iter().enumerate() {
            let is_rec = self.layers.get(i).map(|l| matches!(l.attn, StdAttn::ShortConv(_) | StdAttn::Gdn(_))).unwrap_or(false);
            if is_rec || kb == 0 {
                kv_k.push(Vec::new());
                kv_v.push(Vec::new());
            } else {
                let ckb = kb.min(layer_kv.k.len);
                let cvb = vb.min(layer_kv.v.len);
                let mut k_buf = vec![0u8; ckb];
                let mut v_buf = vec![0u8; cvb];
                unsafe {
                    if ckb > 0 {
                        rad_hip::hipMemcpy(k_buf.as_mut_ptr() as *mut core::ffi::c_void, layer_kv.k.ptr, ckb, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST);
                    }
                    if cvb > 0 {
                        rad_hip::hipMemcpy(v_buf.as_mut_ptr() as *mut core::ffi::c_void, layer_kv.v.ptr, cvb, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST);
                    }
                }
                kv_k.push(k_buf);
                kv_v.push(v_buf);
            }
        }
        let mut loop_kv_k = Vec::new();
        let mut loop_kv_v = Vec::new();
        if let Some(ref lp) = self.looped {
            let cl = lp.core_len();
            for (slot, lkv) in lp.extra_kv.iter().enumerate() {
                let li = lp.core_start + (slot % cl);
                let is_rec = self.layers.get(li).map(|l| matches!(l.attn, StdAttn::ShortConv(_) | StdAttn::Gdn(_))).unwrap_or(false);
                if is_rec || kb == 0 {
                    loop_kv_k.push(Vec::new());
                    loop_kv_v.push(Vec::new());
                } else {
                    let ckb = kb.min(lkv.k.len);
                    let cvb = vb.min(lkv.v.len);
                    let mut k_buf = vec![0u8; ckb];
                    let mut v_buf = vec![0u8; cvb];
                    unsafe {
                        if ckb > 0 {
                            rad_hip::hipMemcpy(k_buf.as_mut_ptr() as *mut core::ffi::c_void, lkv.k.ptr, ckb, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST);
                        }
                        if cvb > 0 {
                            rad_hip::hipMemcpy(v_buf.as_mut_ptr() as *mut core::ffi::c_void, lkv.v.ptr, cvb, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST);
                        }
                    }
                    loop_kv_k.push(k_buf);
                    loop_kv_v.push(v_buf);
                }
            }
        }
        let mut qsa_k_pool = Vec::new();
        let mut qsa_k_pool_s = Vec::new();
        if let Some(ref qsa) = self.qsa {
            let n_pools = n / qsa.kpool;
            let pool_q_b = n_pools * qsa.idx_dim;
            let pool_s_b = n_pools * 4;
            let s_off = qsa.pool_cap * qsa.idx_dim;
            for kvl_opt in &qsa.kv {
                if let Some(ref kvl) = kvl_opt {
                    let mut pb = vec![0u8; pool_q_b];
                    let mut psb = vec![0u8; pool_s_b];
                    if pool_q_b > 0 {
                        unsafe {
                            rad_hip::hipMemcpy(pb.as_mut_ptr() as *mut core::ffi::c_void, kvl.k_pool.ptr, pool_q_b, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST);
                            rad_hip::hipMemcpy(
                                psb.as_mut_ptr() as *mut core::ffi::c_void,
                                (kvl.k_pool.ptr as *const u8).add(s_off) as *const core::ffi::c_void,
                                pool_s_b,
                                rad_hip::HIP_MEMCPY_DEVICE_TO_HOST,
                            );
                        }
                    }
                    qsa_k_pool.push(pb);
                    qsa_k_pool_s.push(psb);
                } else {
                    qsa_k_pool.push(Vec::new());
                    qsa_k_pool_s.push(Vec::new());
                }
            }
        }
        Ok(StdPrefixSnap {
            tokens: snap.tokens.clone(),
            kv_in_place: false,
            kv_k,
            kv_v,
            conv_states: snap.conv_states.clone(),
            gdn_ssm_states: snap.gdn_ssm_states.clone(),
            ple_prev_tokens: snap.ple_prev_tokens.clone(),
            ple_conv_states: snap.ple_conv_states.clone(),
            last_hid_host: snap.last_hid_host.clone(),
            loop_kv_k,
            loop_kv_v,
            loop_conv: snap.loop_conv.clone(),
            loop_gdn: snap.loop_gdn.clone(),
            qsa_k_raw: snap.qsa_k_raw.clone(),
            qsa_k_pool,
            qsa_k_pool_s,
        })
    }

    pub fn save_prefix_snapshot_ext(&self, tokens: &[i32], d_last_hid: *const f32, kv_in_place: bool) -> Result<StdPrefixSnap> {
        if self.tt_qwen4.is_some() || self.tt_muse().is_some() {
            anyhow::bail!("prefix snapshot unsupported on native tt engine");
        }
        let n = tokens.len();
        let (kb, vb) = if kv_in_place { (0, 0) } else { Self::kv_layer_bytes(n, self.cfg.n_head_kv, self.cfg.head_dim, self.kv_tq_bits) };
        unsafe {
            rad_hip::hipStreamSynchronize(self.stream);
        }
        let mut kv_k = Vec::with_capacity(self.kv.len());
        let mut kv_v = Vec::with_capacity(self.kv.len());
        for (i, layer_kv) in self.kv.iter().enumerate() {
            let is_rec = self.layers.get(i).map(|l| matches!(l.attn, StdAttn::ShortConv(_) | StdAttn::Gdn(_))).unwrap_or(false);
            if is_rec || kb == 0 {
                kv_k.push(Vec::new());
                kv_v.push(Vec::new());
            } else {
                let ckb = kb.min(layer_kv.k.len);
                let cvb = vb.min(layer_kv.v.len);
                let mut k_buf = vec![0u8; ckb];
                let mut v_buf = vec![0u8; cvb];
                unsafe {
                    if ckb > 0 {
                        rad_hip::hipMemcpy(k_buf.as_mut_ptr() as *mut core::ffi::c_void, layer_kv.k.ptr, ckb, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST);
                    }
                    if cvb > 0 {
                        rad_hip::hipMemcpy(v_buf.as_mut_ptr() as *mut core::ffi::c_void, layer_kv.v.ptr, cvb, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST);
                    }
                }
                kv_k.push(k_buf);
                kv_v.push(v_buf);
            }
        }
        let mut conv_states = Vec::with_capacity(self.conv_states.len());
        for c in &self.conv_states {
            if let Some(buf) = c {
                let mut h = vec![0u8; buf.len];
                dev_copy_to_host(buf, &mut h)?;
                conv_states.push(Some(h));
            } else {
                conv_states.push(None);
            }
        }
        let mut gdn_ssm_states = Vec::with_capacity(self.gdn_ssm_states.len());
        for g in &self.gdn_ssm_states {
            if let Some(buf) = g {
                let mut h = vec![0u8; buf.len];
                dev_copy_to_host(buf, &mut h)?;
                gdn_ssm_states.push(Some(h));
            } else {
                gdn_ssm_states.push(None);
            }
        }
        let (ple_prev_tokens, ple_conv_states) = if let Some(ref ple) = self.ple {
            ple.save_host_state()?
        } else {
            (Vec::new(), Vec::new())
        };
        let hid_dim = self.hc.as_ref().map(|h| h.hc_dim).unwrap_or(self.cfg.n_embd);
        let hid_bytes = hid_dim * 4;
        let mut last_hid_host = vec![0u8; hid_bytes];
        if !d_last_hid.is_null() {
            unsafe {
                rad_hip::hipMemcpy(
                    last_hid_host.as_mut_ptr() as *mut core::ffi::c_void,
                    d_last_hid as *const core::ffi::c_void,
                    hid_bytes,
                    rad_hip::HIP_MEMCPY_DEVICE_TO_HOST,
                );
            }
        }
        let (mut loop_kv_k, mut loop_kv_v, mut loop_conv, mut loop_gdn) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        if let Some(ref lp) = self.looped {
            let cl = lp.core_len();
            for (slot, lkv) in lp.extra_kv.iter().enumerate() {
                let li = lp.core_start + (slot % cl);
                let is_rec = self.layers.get(li).map(|l| matches!(l.attn, StdAttn::ShortConv(_) | StdAttn::Gdn(_))).unwrap_or(false);
                if is_rec || kb == 0 {
                    loop_kv_k.push(Vec::new());
                    loop_kv_v.push(Vec::new());
                } else {
                    let ckb = kb.min(lkv.k.len);
                    let cvb = vb.min(lkv.v.len);
                    let mut k_buf = vec![0u8; ckb];
                    let mut v_buf = vec![0u8; cvb];
                    unsafe {
                        if ckb > 0 {
                            rad_hip::hipMemcpy(k_buf.as_mut_ptr() as *mut core::ffi::c_void, lkv.k.ptr, ckb, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST);
                        }
                        if cvb > 0 {
                            rad_hip::hipMemcpy(v_buf.as_mut_ptr() as *mut core::ffi::c_void, lkv.v.ptr, cvb, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST);
                        }
                    }
                    loop_kv_k.push(k_buf);
                    loop_kv_v.push(v_buf);
                }
            }
            for c in &lp.extra_conv {
                if let Some(buf) = c {
                    let mut h = vec![0u8; buf.len];
                    dev_copy_to_host(buf, &mut h)?;
                    loop_conv.push(Some(h));
                } else {
                    loop_conv.push(None);
                }
            }
            for g in &lp.extra_gdn {
                if let Some(buf) = g {
                    let mut h = vec![0u8; buf.len];
                    dev_copy_to_host(buf, &mut h)?;
                    loop_gdn.push(Some(h));
                } else {
                    loop_gdn.push(None);
                }
            }
        }
        let mut qsa_k_raw = Vec::new();
        let mut qsa_k_pool = Vec::new();
        let mut qsa_k_pool_s = Vec::new();
        if let Some(ref qsa) = self.qsa {
            let n_pools = n / qsa.kpool;
            let tail_start = n_pools * qsa.kpool;
            let tail_n = n - tail_start;
            let tok_b = qsa.idx_dim * 2;
            let pool_q_b = if kv_in_place { 0 } else { n_pools * qsa.idx_dim };
            let pool_s_b = if kv_in_place { 0 } else { n_pools * 4 };
            let s_off = qsa.pool_cap * qsa.idx_dim;
            for kvl_opt in &qsa.kv {
                if let Some(ref kvl) = kvl_opt {
                    let mut rb = vec![0u8; tail_n * tok_b];
                    let mut pb = vec![0u8; pool_q_b];
                    let mut psb = vec![0u8; pool_s_b];
                    unsafe {
                        for ti in 0..tail_n {
                            let rpos = (tail_start + ti) & (crate::arch::qsa::QSA_RAW_RING - 1);
                            rad_hip::hipMemcpy(
                                rb.as_mut_ptr().add(ti * tok_b) as *mut core::ffi::c_void,
                                (kvl.k_raw.ptr as *const u8).add(rpos * tok_b) as *const core::ffi::c_void,
                                tok_b,
                                rad_hip::HIP_MEMCPY_DEVICE_TO_HOST,
                            );
                        }
                        if pool_q_b > 0 {
                            rad_hip::hipMemcpy(pb.as_mut_ptr() as *mut core::ffi::c_void, kvl.k_pool.ptr, pool_q_b, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST);
                            rad_hip::hipMemcpy(
                                psb.as_mut_ptr() as *mut core::ffi::c_void,
                                (kvl.k_pool.ptr as *const u8).add(s_off) as *const core::ffi::c_void,
                                pool_s_b,
                                rad_hip::HIP_MEMCPY_DEVICE_TO_HOST,
                            );
                        }
                    }
                    qsa_k_raw.push(rb);
                    qsa_k_pool.push(pb);
                    qsa_k_pool_s.push(psb);
                } else {
                    qsa_k_raw.push(Vec::new());
                    qsa_k_pool.push(Vec::new());
                    qsa_k_pool_s.push(Vec::new());
                }
            }
        }
        Ok(StdPrefixSnap {
            tokens: tokens.to_vec(),
            kv_in_place,
            kv_k,
            kv_v,
            conv_states,
            gdn_ssm_states,
            ple_prev_tokens,
            ple_conv_states,
            last_hid_host,
            loop_kv_k,
            loop_kv_v,
            loop_conv,
            loop_gdn,
            qsa_k_raw,
            qsa_k_pool,
            qsa_k_pool_s,
        })
    }

    pub fn restore_prefix_snapshot(&mut self, snap: &StdPrefixSnap) -> Result<()> {
        if self.tt_qwen4.is_some() || self.tt_muse().is_some() {
            anyhow::bail!("prefix snapshot unsupported on native tt engine");
        }
        self.flush_pending_multi_gdn_commit();
        self.seq0_clean = false;
        let s = self.stream;
        for (layer_kv, (k_src, v_src)) in self.kv.iter().zip(snap.kv_k.iter().zip(snap.kv_v.iter())) {
            if !k_src.is_empty() {
                let ckb = k_src.len().min(layer_kv.k.len);
                let cvb = v_src.len().min(layer_kv.v.len);
                unsafe {
                    crate::arch::ops_ext::rad_llm_qsa_kmx_invalidate(layer_kv.k.ptr);
                    if ckb > 0 {
                        rad_hip::hipMemcpyAsync(layer_kv.k.ptr, k_src.as_ptr() as *const core::ffi::c_void, ckb, rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, s);
                    }
                    if cvb > 0 {
                        rad_hip::hipMemcpyAsync(layer_kv.v.ptr, v_src.as_ptr() as *const core::ffi::c_void, cvb, rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, s);
                    }
                }
            }
        }
        for (dst, src) in self.conv_states.iter().zip(snap.conv_states.iter()) {
            if let (Some(d), Some(h)) = (dst, src) {
                unsafe {
                    rad_hip::hipMemcpyAsync(d.ptr, h.as_ptr() as *const core::ffi::c_void, h.len(), rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, s);
                }
            }
        }
        for (dst, src) in self.gdn_ssm_states.iter().zip(snap.gdn_ssm_states.iter()) {
            if let (Some(d), Some(h)) = (dst, src) {
                unsafe {
                    rad_hip::hipMemcpyAsync(d.ptr, h.as_ptr() as *const core::ffi::c_void, h.len(), rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, s);
                }
            }
        }
        if let Some(ref mut lp) = self.looped {
            for (lkv, (ks, vs)) in lp.extra_kv.iter().zip(snap.loop_kv_k.iter().zip(snap.loop_kv_v.iter())) {
                if !ks.is_empty() {
                    let ckb = ks.len().min(lkv.k.len);
                    let cvb = vs.len().min(lkv.v.len);
                    unsafe {
                        if ckb > 0 {
                            rad_hip::hipMemcpyAsync(lkv.k.ptr, ks.as_ptr() as *const core::ffi::c_void, ckb, rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, s);
                        }
                        if cvb > 0 {
                            rad_hip::hipMemcpyAsync(lkv.v.ptr, vs.as_ptr() as *const core::ffi::c_void, cvb, rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, s);
                        }
                    }
                }
            }
            for (dst, src) in lp.extra_conv.iter().zip(snap.loop_conv.iter()) {
                if let (Some(d), Some(h)) = (dst, src) {
                    unsafe {
                        rad_hip::hipMemcpyAsync(d.ptr, h.as_ptr() as *const core::ffi::c_void, h.len(), rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, s);
                    }
                }
            }
            for (dst, src) in lp.extra_gdn.iter().zip(snap.loop_gdn.iter()) {
                if let (Some(d), Some(h)) = (dst, src) {
                    unsafe {
                        rad_hip::hipMemcpyAsync(d.ptr, h.as_ptr() as *const core::ffi::c_void, h.len(), rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, s);
                    }
                }
            }
        }
        if let Some(ref qsa) = self.qsa {
            let n = snap.tokens.len();
            let tail_start = (n / qsa.kpool) * qsa.kpool;
            let tok_b = qsa.idx_dim * 2;
            let s_off = qsa.pool_cap * qsa.idx_dim;
            for (idx, kvl_opt) in qsa.kv.iter().enumerate() {
                if let Some(ref kvl) = kvl_opt {
                    let rb = snap.qsa_k_raw.get(idx).map(|v| v.as_slice()).unwrap_or(&[]);
                    let pb = snap.qsa_k_pool.get(idx).map(|v| v.as_slice()).unwrap_or(&[]);
                    let psb = snap.qsa_k_pool_s.get(idx).map(|v| v.as_slice()).unwrap_or(&[]);
                    unsafe {
                        let tail_n = rb.len() / tok_b.max(1);
                        for ti in 0..tail_n {
                            let rpos = (tail_start + ti) & (crate::arch::qsa::QSA_RAW_RING - 1);
                            rad_hip::hipMemcpyAsync(
                                (kvl.k_raw.ptr as *mut u8).add(rpos * tok_b) as *mut core::ffi::c_void,
                                rb.as_ptr().add(ti * tok_b) as *const core::ffi::c_void,
                                tok_b,
                                rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                                s,
                            );
                        }
                        if !pb.is_empty() {
                            rad_hip::hipMemcpyAsync(kvl.k_pool.ptr, pb.as_ptr() as *const core::ffi::c_void, pb.len(), rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, s);
                        }
                        if !psb.is_empty() {
                            rad_hip::hipMemcpyAsync(
                                (kvl.k_pool.ptr as *mut u8).add(s_off) as *mut core::ffi::c_void,
                                psb.as_ptr() as *const core::ffi::c_void,
                                psb.len(),
                                rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                                s,
                            );
                        }
                    }
                }
            }
        }
        if let Some(ref mut ple) = self.ple {
            ple.restore_host_state(&snap.ple_prev_tokens, &snap.ple_conv_states)?;
        }
        self.pos = snap.tokens.len();
        Ok(())
    }

    pub fn prefill_from_pos_with_mtp(
        &mut self,
        mut mtp: Option<&mut QwenMtpDrafter>,
        tokens: &[i32],
        start_pos: usize,
        prev_hid_host: Option<&[u8]>,
        checkpoint_pos: Option<usize>,
        turn_checkpoint_pos: Option<usize>,
    ) -> Result<(i32, DevBuf, Option<(StdPrefixSnap, Option<MtpPrefixSnap>)>, Option<(StdPrefixSnap, Option<MtpPrefixSnap>)>)> {
        let total = tokens.len();
        if total == 0 || start_pos >= total {
            anyhow::bail!("invalid prefill range start_pos={start_pos} total={total}");
        }
        if let Some(tt) = self.tt_muse() {
            if start_pos == 0 {
                let _ = tt.reset_seq(0);
            }
            let slice = &tokens[start_pos..];
            let tok = tt.prefill(0, slice, start_pos).map_err(|e| anyhow::anyhow!("{e}"))?;
            self.pos = total;
            return Ok((tok, dev_alloc(16)?, None, None));
        }
        if let Some(tt) = self.tt_qwen4.clone() {
            if start_pos == 0 {
                let _ = tt.reset_seq(0);
                self.tt_reset_ple_prev(0);
            }
            let slice = &tokens[start_pos..];
            let ple_emb = self.tt_gather_ple_seq(0, slice);
            let tok = tt.prefill(0, slice, &ple_emb, start_pos).map_err(|e| anyhow::anyhow!("{e}"))?;
            self.pos = total;
            self.tt_advance_ple_prev(0, slice);
            return Ok((tok, dev_alloc(16)?, None, None));
        }
        if start_pos == 0 {
            self.reset();
            if let Some(md) = mtp.as_deref_mut() {
                md.reset();
            }
        }
        let hid_dim = self.hc.as_ref().map(|h| h.hc_dim).unwrap_or(self.cfg.n_embd);
        let hid_bytes = hid_dim * 4;
        let d_prev_hid = dev_alloc(hid_bytes)?;
        let s = self.stream;
        if start_pos > 0 {
            if let Some(ph) = prev_hid_host {
                if ph.len() == hid_bytes {
                    unsafe {
                        rad_hip::hipMemcpyAsync(d_prev_hid.ptr, ph.as_ptr() as *const core::ffi::c_void, hid_bytes, rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, s);
                    }
                }
            }
        }
        let mut saved_cp: Option<(StdPrefixSnap, Option<MtpPrefixSnap>)> = None;
        let mut saved_turn: Option<(StdPrefixSnap, Option<MtpPrefixSnap>)> = None;
        let mut off = start_pos;
        let mut last_chunk_len = 1usize;
        while off < total {
            let mut chunk = (total - off).min(self.max_batch);
            for cp_opt in [checkpoint_pos, turn_checkpoint_pos] {
                if let Some(cp) = cp_opt {
                    if off < cp && off + chunk > cp {
                        chunk = cp - off;
                    }
                }
            }
            let pos_ids: Vec<i32> = (off..off + chunk).map(|i| i as i32).collect();
            self.forward_chunk_ext(Some(&tokens[off..off + chunk]), None, &pos_ids, off, None, None, None)?;
            let src_ptr = self.hc.as_ref().map(|h| h.streams.ptr).unwrap_or(self.cur.ptr) as *const f32;
            if let Some(md) = mtp.as_deref_mut() {
                if off > 0 {
                    md.prefill_chunk_from_target(self, &tokens[off..off + 1], d_prev_hid.ptr as *const f32, off - 1, false)?;
                }
                if chunk > 1 {
                    md.prefill_chunk_from_target(self, &tokens[off + 1..off + chunk], src_ptr, off, false)?;
                }
            }
            unsafe {
                let last_h = src_ptr.add((chunk - 1) * hid_dim) as *const core::ffi::c_void;
                rad_hip::hipMemcpyAsync(d_prev_hid.ptr, last_h, hid_bytes, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
            }
            off += chunk;
            self.pos = off;
            last_chunk_len = chunk;
            if checkpoint_pos == Some(off) && off < total {
                let t_snap = self.save_prefix_snapshot(&tokens[..off], d_prev_hid.ptr as *const f32)?;
                let m_snap = if let Some(md) = mtp.as_deref() {
                    Some(md.save_prefix_snapshot(off.saturating_sub(1))?)
                } else {
                    None
                };
                saved_cp = Some((t_snap, m_snap));
            }
            if turn_checkpoint_pos == Some(off) && off < total && checkpoint_pos != Some(off) {
                let t_snap = self.save_prefix_snapshot_ext(&tokens[..off], d_prev_hid.ptr as *const f32, true)?;
                let m_snap = if let Some(md) = mtp.as_deref() {
                    Some(md.save_prefix_snapshot(off.saturating_sub(1))?)
                } else {
                    None
                };
                saved_turn = Some((t_snap, m_snap));
            }
        }
        let first_tok = self.compute_last_logits_and_argmax(last_chunk_len - 1)?;
        Ok((first_tok, d_prev_hid, saved_cp, saved_turn))
    }

    pub(super) fn supports_dev_cap_pack(&self) -> bool {
        (self.cfg.n_embd & 3) == 0
            && unsafe {
                ops_ext::rad_llm_cap_pack_f32(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    0,
                    0,
                    0,
                    0,
                ) != -1
            }
    }

    pub(super) fn begin_prefill_dev_cap(&mut self, layer_ids: &[usize], skip: usize, keep: usize) -> Result<bool> {
        if keep == 0 || !self.supports_dev_cap_pack() {
            return Ok(false);
        }
        let need_elems = keep * layer_ids.len() * self.cfg.n_embd;
        let need_alloc = match self.prefill_cap.as_ref() {
            Some(c) if c.cap_elems >= need_elems => false,
            _ => true,
        };
        if need_alloc {
            let alloc_elems = need_elems.max(1024 * layer_ids.len().max(1) * self.cfg.n_embd);
            let buf = dev_alloc(alloc_elems * 4)?;
            self.prefill_cap = Some(PrefillDevCap {
                layer_ids: layer_ids.to_vec(),
                buf,
                cap_elems: alloc_elems,
                skip,
                keep,
                active: true,
            });
        } else if let Some(ref mut c) = self.prefill_cap {
            c.layer_ids.clear();
            c.layer_ids.extend_from_slice(layer_ids);
            c.skip = skip;
            c.keep = keep;
            c.active = true;
        }
        Ok(true)
    }

    pub(super) fn end_prefill_dev_cap(&mut self) -> *const f32 {
        if let Some(ref mut c) = self.prefill_cap {
            c.active = false;
            c.buf.ptr as *const f32
        } else {
            std::ptr::null()
        }
    }

    pub(super) fn maybe_capture_layer(
        &self,
        tap_idx: usize,
        b: usize,
        is_block_input: bool,
        capture_layers: &mut Option<&mut Vec<(usize, Vec<f32>)>>,
    ) -> Result<()> {
        let s = self.stream;
        if let Some(ref dc) = self.prefill_cap {
            if dc.active {
                if let Some(ci) = dc.layer_ids.iter().position(|&idx| idx == tap_idx) {
                    let src_ptr = if is_block_input {
                        if tap_idx == 0 {
                            self.cur.ptr as *const f32
                        } else {
                            self.norm_buf.ptr as *const f32
                        }
                    } else if let Some(ref hc) = self.hc {
                        hc.mean_collapse_to(s, self.norm_buf.ptr as *mut f32, b);
                        self.norm_buf.ptr as *const f32
                    } else {
                        self.cur.ptr as *const f32
                    };
                    let rc = unsafe {
                        ops_ext::rad_llm_cap_pack_f32(
                            s,
                            src_ptr,
                            dc.buf.ptr as *mut f32,
                            self.cfg.n_embd as i32,
                            dc.layer_ids.len() as i32,
                            ci as i32,
                            dc.skip as i32,
                            dc.keep as i32,
                        )
                    };
                    if rc != 0 {
                        anyhow::bail!("rad_llm_cap_pack_f32 failed rc={rc}");
                    }
                }
                return Ok(());
            }
        }
        if let Some(ref mut cap) = capture_layers {
            if let Some((_, dst)) = cap.iter_mut().find(|(idx, _)| *idx == tap_idx) {
                let src_buf = if is_block_input {
                    if tap_idx == 0 { &self.cur } else { &self.norm_buf }
                } else if let Some(ref hc) = self.hc {
                    hc.mean_collapse_to(s, self.norm_buf.ptr as *mut f32, b);
                    &self.norm_buf
                } else {
                    &self.cur
                };
                unsafe { rad_hip::hipStreamSynchronize(s) };
                dst.resize(b * self.cfg.n_embd, 0.0);
                let raw = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, dst.len() * 4) };
                dev_copy_to_host(src_buf, raw)?;
            }
        }
        Ok(())
    }

    pub fn prefill_from_pos_with_ubtree(
        &mut self,
        dr: &mut UBTreeDrafter,
        tokens: &[i32],
        start_pos: usize,
        checkpoint_pos: Option<usize>,
        turn_checkpoint_pos: Option<usize>,
    ) -> Result<(i32, Option<(StdPrefixSnap, UbtPrefixSnap)>, Option<(StdPrefixSnap, UbtPrefixSnap)>)> {
        self.prefill_from_pos_with_ubtree_cb(dr, tokens, start_pos, checkpoint_pos, turn_checkpoint_pos, |_, t| t)
    }

    pub fn prefill_from_pos_with_ubtree_cb<F>(
        &mut self,
        dr: &mut UBTreeDrafter,
        tokens: &[i32],
        start_pos: usize,
        checkpoint_pos: Option<usize>,
        turn_checkpoint_pos: Option<usize>,
        mut on_first: F,
    ) -> Result<(i32, Option<(StdPrefixSnap, UbtPrefixSnap)>, Option<(StdPrefixSnap, UbtPrefixSnap)>)>
    where
        F: FnMut(&mut Self, i32) -> i32,
    {
        let total = tokens.len();
        if total == 0 || start_pos >= total {
            anyhow::bail!("invalid prefill range start_pos={start_pos} total={total}");
        }
        if let Some(tt) = self.tt_muse() {
            if start_pos == 0 {
                let _ = tt.reset_seq(0);
            }
            let slice = &tokens[start_pos..];
            let tok = tt.prefill(0, slice, start_pos).map_err(|e| anyhow::anyhow!("{e}"))?;
            self.pos = total;
            return Ok((on_first(self, tok), None, None));
        }
        if let Some(tt) = self.tt_qwen4.clone() {
            if start_pos == 0 {
                let _ = tt.reset_seq(0);
                self.tt_reset_ple_prev(0);
            }
            let slice = &tokens[start_pos..];
            let ple_emb = self.tt_gather_ple_seq(0, slice);
            let tok = tt.prefill(0, slice, &ple_emb, start_pos).map_err(|e| anyhow::anyhow!("{e}"))?;
            self.pos = total;
            self.tt_advance_ple_prev(0, slice);
            return Ok((on_first(self, tok), None, None));
        }
        if start_pos == 0 {
            self.reset();
            dr.reset();
        }
        let n_embd = self.cfg.n_embd;
        let target_layer_ids = dr.target_layer_ids.clone();
        let cap_layer_ids: Vec<usize> = target_layer_ids.iter().map(|&lid| lid + 1).collect();
        let n_cap = target_layer_ids.len();
        let mut saved_cp: Option<(StdPrefixSnap, UbtPrefixSnap)> = None;
        let mut saved_turn: Option<(StdPrefixSnap, UbtPrefixSnap)> = None;
        let mut off = start_pos;
        let mut last_chunk_len = 1usize;
        let mut early_first: Option<i32> = None;
        let swa_tail = dr.swa_keep_tail();
        while off < total {
            let mut chunk = (total - off).min(self.max_batch);
            for cp_opt in [checkpoint_pos, turn_checkpoint_pos] {
                if let Some(cp) = cp_opt {
                    if off < cp && off + chunk > cp {
                        chunk = cp - off;
                    }
                }
            }
            let is_final = off + chunk == total;
            let pos_ids: Vec<i32> = (off..off + chunk).map(|i| i as i32).collect();
            let (skip, keep) = match swa_tail {
                Some(w) => {
                    let mut earliest = total.saturating_sub(w);
                    for cp_opt in [checkpoint_pos, turn_checkpoint_pos] {
                        if let Some(cp) = cp_opt {
                            if cp > off {
                                earliest = earliest.min(cp.saturating_sub(w));
                            }
                        }
                    }
                    if earliest >= off + chunk {
                        (chunk, 0)
                    } else {
                        let sk = earliest.saturating_sub(off).min(chunk);
                        (sk, chunk - sk)
                    }
                }
                None => (0, chunk),
            };
            if keep > 0 {
                let tail_final = if cap_layer_ids.iter().all(|&c| c < self.layers.len()) { 1 } else { 0 };
                if self.begin_prefill_dev_cap(&cap_layer_ids, skip, keep)? {
                    self.skip_last_layer_tail = if !is_final { 2 } else { tail_final };
                    let run_res = self.forward_chunk_ext(Some(&tokens[off..off + chunk]), None, &pos_ids, off, None, None, None);
                    let cap_ptr = self.end_prefill_dev_cap();
                    run_res?;
                    if is_final {
                        self.pos = off + chunk;
                        let t_arg = self.compute_last_logits_and_argmax(chunk - 1)?;
                        early_first = Some(on_first(self, t_arg));
                    }
                    if skip > 0 {
                        dr.ctx_len = off + skip;
                    }
                    dr.inject_context_dev_seq(0, self.stream, cap_ptr, off + skip, keep)?;
                } else {
                    let mut cap: Vec<(usize, Vec<f32>)> = cap_layer_ids
                        .iter()
                        .map(|&lid| (lid, Vec::new()))
                        .collect();
                    self.skip_last_layer_tail = if !is_final { 2 } else { tail_final };
                    self.forward_chunk_ext(Some(&tokens[off..off + chunk]), None, &pos_ids, off, None, Some(&mut cap), None)?;
                    if is_final {
                        self.pos = off + chunk;
                        let t_arg = self.compute_last_logits_and_argmax(chunk - 1)?;
                        early_first = Some(on_first(self, t_arg));
                    }
                    if skip > 0 {
                        dr.ctx_len = off + skip;
                    }
                    let mut concat_feats = vec![0.0f32; keep * n_cap * n_embd];
                    for t in 0..keep {
                        let src_t = skip + t;
                        let dst_tok = t * n_cap * n_embd;
                        for (ci, (_, buf)) in cap.iter().enumerate() {
                            let src_off = src_t * n_embd;
                            let dst_off = dst_tok + ci * n_embd;
                            concat_feats[dst_off..dst_off + n_embd].copy_from_slice(&buf[src_off..src_off + n_embd]);
                        }
                    }
                    dr.inject_context(&concat_feats, off + skip, keep)?;
                }
            } else {
                self.skip_last_layer_tail = if !is_final { 2 } else { 0 };
                self.forward_chunk_ext(Some(&tokens[off..off + chunk]), None, &pos_ids, off, None, None, None)?;
                dr.ctx_len = off + chunk;
            }
            off += chunk;
            self.pos = off;
            last_chunk_len = chunk;
            if checkpoint_pos == Some(off) && off < total {
                let t_snap = self.save_prefix_snapshot(&tokens[..off], std::ptr::null())?;
                let u_snap = dr.save_prefix_snapshot(off)?;
                saved_cp = Some((t_snap, u_snap));
            }
            if turn_checkpoint_pos == Some(off) && off < total && checkpoint_pos != Some(off) {
                let t_snap = self.save_prefix_snapshot_ext(&tokens[..off], std::ptr::null(), true)?;
                let u_snap = dr.save_prefix_snapshot_in_place(off);
                saved_turn = Some((t_snap, u_snap));
            }
        }
        let first_tok = match early_first {
            Some(t) => t,
            None => {
                let t_arg = self.compute_last_logits_and_argmax(last_chunk_len - 1)?;
                on_first(self, t_arg)
            }
        };
        Ok((first_tok, saved_cp, saved_turn))
    }
}
