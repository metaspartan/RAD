use anyhow::Result;
use rad_hip::{DevBuf, HipStream};
use crate::arch::standard::StandardLlm;
use crate::weights::dev_alloc;

static QWEN4_DRAFT_BITS: &[u8] = include_bytes!("qwen4_draft_vocab.bin");

pub struct MtpDraftVocab {
    in_subset: Vec<u8>,
    ids: Vec<i32>,
    base_len: usize,
    max_dyn: usize,
    packed_len: usize,
    d_sub_ids: DevBuf,
}

impl MtpDraftVocab {
    pub fn try_new(target: &StandardLlm) -> Result<Option<Self>> {
        let disabled = std::env::var("RAD_MTP_DRAFT_SUBSET").map(|v| v == "0").unwrap_or(false);
        if disabled {
            return Ok(None);
        }
        let prefix_len = std::env::var("RAD_MTP_DRAFT_PREFIX")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(65_536);
        Self::try_new_with_prefix(target, prefix_len)
    }

    pub fn try_new_with_prefix(target: &StandardLlm, prefix_req: usize) -> Result<Option<Self>> {
        let vocab_size = target.cfg.vocab_size;
        if vocab_size < 65_536 || !target.can_screen_lm_head(1) {
            return Ok(None);
        }
        let prefix_len = prefix_req.min(vocab_size);
        let mut in_subset = vec![0u8; vocab_size];
        let mut ids = Vec::with_capacity(prefix_len + 4096);
        for tid in 0..prefix_len {
            in_subset[tid] = 1;
            ids.push(tid as i32);
        }
        if vocab_size == 248_320 {
            for (bi, &byte) in QWEN4_DRAFT_BITS.iter().enumerate() {
                if byte == 0 {
                    continue;
                }
                let base = bi * 8;
                for bit in 0..8 {
                    if (byte & (1u8 << bit)) != 0 {
                        let tid = base + bit;
                        if tid < vocab_size && in_subset[tid] == 0 {
                            in_subset[tid] = 1;
                            ids.push(tid as i32);
                        }
                    }
                }
            }
        }
        let base_len = ids.len();
        if base_len < 1024 {
            return Ok(None);
        }
        let max_dyn = 512usize;
        let cap = base_len + max_dyn;
        let d_sub_ids = dev_alloc(cap * 4)?;
        let s = target.stream_handle();
        unsafe {
            rad_hip::hipMemcpyAsync(
                d_sub_ids.ptr,
                ids.as_ptr() as *const core::ffi::c_void,
                base_len * 4,
                rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                s,
            );
        }
        if !target.pack_q2u_draft_subset(d_sub_ids.ptr as *const i32, base_len, 0)? {
            return Ok(None);
        }
        Ok(Some(Self {
            in_subset,
            ids,
            base_len,
            max_dyn,
            packed_len: base_len,
            d_sub_ids,
        }))
    }

    pub fn reset_dynamic(&mut self) {
        for &tid in &self.ids[self.base_len..] {
            if tid >= 0 && (tid as usize) < self.in_subset.len() {
                self.in_subset[tid as usize] = 0;
            }
        }
        self.ids.truncate(self.base_len);
        self.packed_len = self.base_len;
    }

    pub fn observe(&mut self, toks: &[i32]) {
        let cap = self.base_len + self.max_dyn;
        if self.ids.len() >= cap {
            return;
        }
        for &t in toks {
            if t >= 0 {
                let u = t as usize;
                if u < self.in_subset.len() && self.in_subset[u] == 0 {
                    self.in_subset[u] = 1;
                    self.ids.push(t);
                    if self.ids.len() >= cap {
                        break;
                    }
                }
            }
        }
    }

    pub fn packed_len(&self) -> usize {
        self.packed_len
    }

    pub fn sync_to_gpu(&mut self, target: &StandardLlm, stream: HipStream) -> Result<usize> {
        let cur_len = self.ids.len();
        if self.packed_len < cur_len {
            let start = self.packed_len;
            let cnt = cur_len - start;
            unsafe {
                let dst = (self.d_sub_ids.ptr as *mut i32).add(start) as *mut core::ffi::c_void;
                let src = self.ids.as_ptr().add(start) as *const core::ffi::c_void;
                rad_hip::hipMemcpyAsync(dst, src, cnt * 4, rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, stream);
            }
            if target.pack_q2u_draft_subset(self.d_sub_ids.ptr as *const i32, cur_len, start)? {
                self.packed_len = cur_len;
            }
        }
        Ok(self.packed_len)
    }
}

pub struct AdaptiveMtpPolicy {
    pub enabled: bool,
    pub max_k: usize,
    depth_ok: [f32; 8],
    depth_n: [f32; 8],
    bin_ok: [f32; 9],
    bin_n: [f32; 9],
    last_confs: Vec<f32>,
    last_acc: usize,
}

impl AdaptiveMtpPolicy {
    pub fn new(hc_mode: bool, has_screen: bool) -> Self {
        let pinned_depth = std::env::var("RAD_MTP_DEPTH").ok().and_then(|s| s.parse::<usize>().ok()).is_some();
        let env_en = std::env::var("RAD_MTP_ADAPTIVE").map(|v| v != "0").unwrap_or(true);
        let enabled = hc_mode && has_screen && env_en && !pinned_depth;
        let max_k = std::env::var("RAD_MTP_MAX_DEPTH")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(3)
            .clamp(2, 6);
        let mut p = Self {
            enabled,
            max_k,
            depth_ok: [0.0; 8],
            depth_n: [0.0; 8],
            bin_ok: [0.0; 9],
            bin_n: [0.0; 9],
            last_confs: Vec::with_capacity(8),
            last_acc: 3,
        };
        p.reset();
        p
    }

    pub fn reset(&mut self) {
        let d_priors = [0.80f32, 0.66, 0.50, 0.34, 0.22, 0.15, 0.10, 0.08];
        for i in 0..8 {
            self.depth_n[i] = 4.0;
            self.depth_ok[i] = 4.0 * d_priors[i];
        }
        for i in 0..9 {
            let prior = ((i as f32 + 0.5) / 9.0).clamp(0.12, 0.94);
            self.bin_n[i] = 4.0;
            self.bin_ok[i] = 4.0 * prior;
        }
        self.last_confs.clear();
        self.last_acc = 3;
    }

    fn bin_of(c: f32) -> usize {
        let v = (c.clamp(0.0, 0.9999) * 9.0) as usize;
        v.min(8)
    }

    fn cal_rate(&self, c: f32) -> f32 {
        let b = Self::bin_of(c);
        (self.bin_ok[b] / self.bin_n[b].max(1e-3)).clamp(0.08, 0.96)
    }

    fn depth_rate(&self, d: usize) -> f32 {
        let idx = d.min(7);
        (self.depth_ok[idx] / self.depth_n[idx].max(1e-3)).clamp(0.08, 0.92)
    }

    pub fn observe_outcome(&mut self, n_acc: usize) {
        self.last_acc = n_acc;
        if self.last_confs.is_empty() {
            return;
        }
        let n_acc_drafts = n_acc.saturating_sub(1);
        for (i, &c) in self.last_confs.iter().enumerate() {
            let b = Self::bin_of(c);
            let di = i.min(7);
            if i < n_acc_drafts {
                self.bin_ok[b] = self.bin_ok[b] * 0.98 + 1.0;
                self.bin_n[b] = self.bin_n[b] * 0.98 + 1.0;
                self.depth_ok[di] = self.depth_ok[di] * 0.96 + 1.0;
                self.depth_n[di] = self.depth_n[di] * 0.96 + 1.0;
            } else if i == n_acc_drafts {
                self.bin_ok[b] = self.bin_ok[b] * 0.98;
                self.bin_n[b] = self.bin_n[b] * 0.98 + 1.0;
                self.depth_ok[di] = self.depth_ok[di] * 0.96;
                self.depth_n[di] = self.depth_n[di] * 0.96 + 1.0;
                break;
            } else {
                break;
            }
        }
        self.last_confs.clear();
    }

    pub fn record_draft_confs(&mut self, confs: &[f32]) {
        self.last_confs.clear();
        self.last_confs.extend_from_slice(confs);
    }

    pub fn extra_depth(&self, confs: &[f32], k0: usize, max_extra: usize) -> usize {
        if !self.enabled || max_extra == 0 || confs.is_empty() {
            return 0;
        }
        let base_cost = 9.2f32;
        let mut e = 1.0f32;
        let mut cum = 1.0f32;
        for (i, &c) in confs.iter().enumerate() {
            let q = self.cal_rate(c).min(self.depth_rate(i) * 1.15);
            cum *= q;
            e += cum;
        }
        let mut cost = base_cost + (k0 as f32) * 1.15f32;
        let last_c = *confs.last().unwrap_or(&0.5);
        let mut extra = 0usize;
        while extra < max_extra {
            let next_d = k0 + extra;
            let q_next = self.depth_rate(next_d).min(self.cal_rate(last_c));
            let step_cost = if next_d <= 2 { 1.35f32 } else { 1.85f32 };
            let g = cum * q_next;
            let e_next = e + g;
            let cost_next = cost + step_cost;
            let margin = if extra == 0 { 1.03f32 } else { 1.02f32 };
            if e_next / cost_next > (e / cost) * margin {
                extra += 1;
                e = e_next;
                cost = cost_next;
                cum = g;
            } else {
                break;
            }
        }
        extra
    }
}
