use anyhow::Result;
use rad_hip::DevBuf;
use crate::arch::mla;
use crate::arch::ops_ext;
use crate::arch::q4hc;
use crate::arch::qsa::QsaKvLayer;
use crate::arch::standard::{StandardLlm, StdAttn, StdFfn, StdKvLayer};
use crate::ops;
use crate::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, LinearFormat};

pub(super) struct StdSeqSlot {
    pub(super) pos: usize,
    pub(super) max_ctx: usize,
    pub(super) kv: Vec<StdKvLayer>,
    pub(super) qsa_kv: Vec<Option<QsaKvLayer>>,
    pub(super) conv_states: Vec<Option<DevBuf>>,
    pub(super) gdn_ssm_states: Vec<Option<DevBuf>>,
    pub(super) ple_prev_tokens: Vec<i32>,
    pub(super) ple_conv_states: Vec<DevBuf>,
    pub(super) clean: bool,
    pub(super) d_anchor_h: DevBuf,
    pub(super) d_anchor_taps: Option<DevBuf>,
}

pub(super) struct StdMultiState {
    pub(super) max_seqs: usize,
    pub(super) extra: Vec<StdSeqSlot>,
    pub(super) logits_multi: DevBuf,
    pub(super) d_args_multi: DevBuf,
    pub(super) last_b: usize,
    pub(super) logits_screened: bool,
    pub(super) logits_from_proj_out: bool,
    pub(super) multi_graphs: Vec<(Vec<usize>, bool, bool, rad_hip::CapturedGraph)>,
    pub(super) multi_graph_warmed: Vec<(Vec<usize>, bool)>,
    pub(super) multi_graph_failed: Vec<(Vec<usize>, bool)>,
}

impl StandardLlm {
    fn alloc_slot(&self, slot_ctx: usize) -> Result<StdSeqSlot> {
        let (k_bytes, v_bytes) = Self::kv_layer_bytes(slot_ctx, self.cfg.n_head_kv, self.cfg.head_dim, self.kv_tq_bits);
        let mut kv = Vec::with_capacity(self.kv.len());
        let mut conv_states: Vec<Option<DevBuf>> = Vec::with_capacity(self.layers.len());
        let mut gdn_ssm_states: Vec<Option<DevBuf>> = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            match &layer.attn {
                StdAttn::ShortConv(sc) => {
                    let slen = sc.l_cache.saturating_sub(1).max(1);
                    let st_bytes = self.cfg.n_embd * slen * 4;
                    let mut st_buf = dev_alloc(st_bytes)?;
                    dev_copy_from(&mut st_buf, &vec![0u8; st_bytes], None)?;
                    conv_states.push(Some(st_buf));
                    gdn_ssm_states.push(None);
                }
                StdAttn::Gdn(gdn) => {
                    let cdim = gdn.n_k_heads * gdn.head_dim * 2 + gdn.n_v_heads * gdn.head_dim;
                    let c_bytes = cdim * gdn.d_conv.saturating_sub(1).max(1) * 4;
                    let mut c_buf = dev_alloc(c_bytes)?;
                    dev_copy_from(&mut c_buf, &vec![0u8; c_bytes], None)?;
                    conv_states.push(Some(c_buf));
                    let gdn_f16 = gdn.head_dim == 128 && std::env::var("RAD_GDN_STATE_F16").map(|v| v != "0").unwrap_or(true);
                    let s_bytes = gdn.n_v_heads * gdn.head_dim * gdn.head_dim * if gdn_f16 { 2 } else { 4 };
                    let mut s_buf = dev_alloc(s_bytes)?;
                    dev_copy_from(&mut s_buf, &vec![0u8; s_bytes], None)?;
                    gdn_ssm_states.push(Some(s_buf));
                }
                _ => {
                    conv_states.push(None);
                    gdn_ssm_states.push(None);
                }
            }
        }
        let swa_ring = self.swa_ring_cap();
        let (swa_k_bytes, swa_v_bytes) = if swa_ring > 0 && swa_ring < slot_ctx {
            Self::kv_layer_bytes(swa_ring, self.cfg.n_head_kv, self.cfg.head_dim, self.kv_tq_bits)
        } else {
            (k_bytes, v_bytes)
        };
        if self.kv.len() == 1 {
            kv.push(StdKvLayer { k: dev_alloc(k_bytes)?, v: dev_alloc(v_bytes)? });
        } else {
            for (li, layer) in self.layers.iter().enumerate() {
                if matches!(layer.attn, StdAttn::ShortConv(_) | StdAttn::Gdn(_) | StdAttn::Dsv41(_)) {
                    kv.push(StdKvLayer { k: dev_alloc(16)?, v: dev_alloc(16)? });
                } else {
                    let is_swa = self.cfg.layer_is_swa.get(self.layer_offset + li).copied().unwrap_or(false);
                    if is_swa && swa_ring > 0 && swa_ring < slot_ctx {
                        let k = dev_alloc(swa_k_bytes)?;
                        let v = dev_alloc(swa_v_bytes)?;
                        Self::register_kv_ring(k.ptr, v.ptr, swa_ring);
                        kv.push(StdKvLayer { k, v });
                    } else {
                        let k = dev_alloc(k_bytes)?;
                        let v = dev_alloc(v_bytes)?;
                        if is_swa && swa_ring > 0 && swa_ring < self.max_ctx {
                            Self::register_kv_ring(k.ptr, v.ptr, swa_ring);
                        }
                        kv.push(StdKvLayer { k, v });
                    }
                }
            }
        }
        let (ple_prev_tokens, ple_conv_states) = if let Some(ref ple) = self.ple {
            ple.alloc_slot_state()?
        } else {
            (Vec::new(), Vec::new())
        };
        let qsa_kv = if let Some(ref qsa) = self.qsa {
            qsa.alloc_kv_slot_ctx(slot_ctx)?
        } else {
            Vec::new()
        };
        let d_anchor_h = dev_alloc(self.cfg.n_embd * 4)?;
        let d_anchor_taps = if !self.anchor_tap_layers.is_empty() {
            Some(dev_alloc(self.anchor_tap_layers.len() * self.cfg.n_embd * 4)?)
        } else {
            None
        };
        Ok(StdSeqSlot { pos: 0, max_ctx: slot_ctx, kv, qsa_kv, conv_states, gdn_ssm_states, ple_prev_tokens, ple_conv_states, clean: true, d_anchor_h, d_anchor_taps })
    }

    fn slot_bytes_estimate_ctx(&self, slot_ctx: usize) -> usize {
        let (k_bytes, v_bytes) = Self::kv_layer_bytes(slot_ctx, self.cfg.n_head_kv, self.cfg.head_dim, self.kv_tq_bits);
        let swa_ring = self.swa_ring_cap();
        let (swa_k_bytes, swa_v_bytes) = if swa_ring > 0 && swa_ring < slot_ctx {
            Self::kv_layer_bytes(swa_ring, self.cfg.n_head_kv, self.cfg.head_dim, self.kv_tq_bits)
        } else {
            (k_bytes, v_bytes)
        };
        let mut tot = 0usize;
        for (li, layer) in self.layers.iter().enumerate() {
            match &layer.attn {
                StdAttn::ShortConv(sc) => {
                    tot += self.cfg.n_embd * sc.l_cache.saturating_sub(1).max(1) * 4;
                }
                StdAttn::Gdn(gdn) => {
                    let cdim = gdn.n_k_heads * gdn.head_dim * 2 + gdn.n_v_heads * gdn.head_dim;
                    tot += cdim * gdn.d_conv.saturating_sub(1).max(1) * 4;
                    let gdn_f16 = gdn.head_dim == 128 && std::env::var("RAD_GDN_STATE_F16").map(|v| v != "0").unwrap_or(true);
                    tot += gdn.n_v_heads * gdn.head_dim * gdn.head_dim * if gdn_f16 { 2 } else { 4 };
                }
                _ => {
                    let is_swa = self.cfg.layer_is_swa.get(self.layer_offset + li).copied().unwrap_or(false);
                    if is_swa && swa_ring > 0 && swa_ring < slot_ctx {
                        tot += swa_k_bytes + swa_v_bytes;
                    } else {
                        tot += k_bytes + v_bytes;
                    }
                }
            }
        }
        if let Some(ref ple) = self.ple {
            tot += ple.slot_bytes();
        }
        if let Some(ref qsa) = self.qsa {
            tot += qsa.slot_bytes_ctx(slot_ctx);
        }
        tot.max(1)
    }

    pub fn slot_max_ctx(&self, seq: usize) -> usize {
        if seq == 0 {
            self.max_ctx
        } else {
            self.multi.as_ref().and_then(|m| m.extra.get(seq - 1)).map(|s| s.max_ctx).unwrap_or(self.max_ctx)
        }
    }

    pub fn enable_multi(&mut self, want_seqs: usize) -> Result<usize> {
        if self.tt_qwen4.is_some() || self.tt_muse().is_some() {
            if want_seqs <= 1 {
                return Ok(1);
            }
            if let Some(ref m) = self.multi {
                return Ok(m.max_seqs);
            }
            let cap = want_seqs.min(16);
            let mut extra = Vec::with_capacity(cap - 1);
            for _ in 1..cap {
                extra.push(StdSeqSlot {
                    pos: 0,
                    max_ctx: self.max_ctx,
                    kv: Vec::new(),
                    qsa_kv: Vec::new(),
                    conv_states: Vec::new(),
                    gdn_ssm_states: Vec::new(),
                    ple_prev_tokens: Vec::new(),
                    ple_conv_states: Vec::new(),
                    clean: true,
                    d_anchor_h: dev_alloc(16)?,
                    d_anchor_taps: None,
                });
            }
            self.multi = Some(StdMultiState {
                max_seqs: cap,
                extra,
                logits_multi: dev_alloc(16)?,
                d_args_multi: dev_alloc(16)?,
                last_b: 0,
                logits_screened: false,
                logits_from_proj_out: false,
                multi_graphs: Vec::new(),
                multi_graph_warmed: Vec::new(),
                multi_graph_failed: Vec::new(),
            });
            return Ok(cap);
        }
        if (!self.has_lm_head && self.tp_world <= 1) || want_seqs <= 1 || self.looped.is_some() || self.dsv41_mhc.is_some() || self.host_embd.is_some() {
            return Ok(1);
        }
        if let Some(ref m) = self.multi {
            return Ok(m.max_seqs);
        }
        let mut cap = want_seqs.min(self.max_batch).min(256);
        let full_per_slot = self.slot_bytes_estimate_ctx(self.max_ctx);
        let force_full = std::env::var("RAD_MULTI_FULL_CTX").ok().as_deref() == Some("1");
        let mut use_tiered = !force_full && self.max_ctx > 36_864 && full_per_slot >= 1024 * 1024 * 1024;
        let mut long_ctx = if use_tiered { 36_864usize.min(self.max_ctx) } else { self.max_ctx };
        let mut short_ctx = if use_tiered { 8_192usize.min(self.max_ctx) } else { self.max_ctx };
        let mut free_b: usize = 0;
        let mut total_b: usize = 0;
        if unsafe { rad_hip::hipMemGetInfo(&mut free_b, &mut total_b) } == rad_hip::HIP_SUCCESS && free_b > 0 {
            let mut avail_b = free_b;
            let mut reserve_b: usize = 512 * 1024 * 1024;
            if total_b >= 60 * 1024 * 1024 * 1024 {
                if let Ok(mi) = std::fs::read_to_string("/proc/meminfo") {
                    for line in mi.lines() {
                        if let Some(rest) = line.strip_prefix("MemAvailable:") {
                            if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<usize>().ok()) {
                                avail_b = avail_b.max(kb.saturating_mul(1024));
                            }
                            break;
                        }
                    }
                }
                reserve_b = if cfg!(target_os = "macos") { 12 * 1024 * 1024 * 1024 } else { 24 * 1024 * 1024 * 1024 };
            }
            let logits_per = self.cfg.vocab_size * 4;
            let budget = avail_b.saturating_sub(reserve_b);
            if !force_full && cap > 1 && (use_tiered || (cap - 1).saturating_mul(full_per_slot + logits_per) > budget) {
                use_tiered = true;
                let tiers: &[(usize, usize)] = &[(36_864, 8_192), (16_384, 8_192), (8_192, 4_096), (4_096, 2_048)];
                long_ctx = 4_096usize.min(self.max_ctx);
                short_ctx = 2_048usize.min(self.max_ctx);
                for &(lc, sc) in tiers {
                    let lc_c = lc.min(self.max_ctx);
                    let sc_c = sc.min(self.max_ctx);
                    let lb = self.slot_bytes_estimate_ctx(lc_c) + logits_per;
                    let sb = self.slot_bytes_estimate_ctx(sc_c) + logits_per;
                    let n_l = 3usize.min(cap - 1);
                    let n_s = (cap - 1).saturating_sub(n_l);
                    if n_l * lb + n_s * sb <= budget {
                        long_ctx = lc_c;
                        short_ctx = sc_c;
                        break;
                    }
                }
            }
            if use_tiered {
                let long_bytes = self.slot_bytes_estimate_ctx(long_ctx) + logits_per;
                let short_bytes = self.slot_bytes_estimate_ctx(short_ctx) + logits_per;
                let mut used = 0usize;
                let mut fit = 0usize;
                for s_idx in 1..cap {
                    let need = if s_idx <= 3 { long_bytes } else { short_bytes };
                    if used + need > budget {
                        break;
                    }
                    used += need;
                    fit += 1;
                }
                cap = cap.min(fit + 1);
            } else {
                let fit = budget / (full_per_slot + logits_per).max(1);
                cap = cap.min(fit + 1);
            }
            if full_per_slot >= 4 * 1024 * 1024 * 1024 {
                cap = cap.min(8);
            }
            eprintln!("rad target multi: want={want_seqs} cap={cap} long_ctx={long_ctx} short_ctx={short_ctx} free_mb={}", free_b >> 20);
        }
        if cap <= 1 {
            return Ok(1);
        }
        let mut extra = Vec::with_capacity(cap - 1);
        for s_idx in 1..cap {
            let s_ctx = if use_tiered {
                if s_idx <= 3 { long_ctx } else { short_ctx }
            } else {
                self.max_ctx
            };
            extra.push(self.alloc_slot(s_ctx)?);
        }
        let logits_multi = dev_alloc(if self.has_lm_head { cap * self.cfg.vocab_size * 4 } else { 16 })?;
        let d_args_multi = dev_alloc(cap * 4)?;
        self.multi = Some(StdMultiState {
            max_seqs: cap,
            extra,
            logits_multi,
            d_args_multi,
            last_b: 0,
            logits_screened: false,
            logits_from_proj_out: false,
            multi_graphs: Vec::new(),
            multi_graph_warmed: Vec::new(),
            multi_graph_failed: Vec::new(),
        });
        Ok(cap)
    }

    pub fn seq_pos(&self, seq: usize) -> usize {
        if seq == 0 {
            self.pos
        } else {
            self.multi.as_ref().and_then(|m| m.extra.get(seq - 1)).map(|s| s.pos).unwrap_or(0)
        }
    }

    pub(super) fn swap_slot_with_zero_raw(&mut self, seq: usize) {
        if seq == 0 {
            return;
        }
        if let Some(ref mut m) = self.multi {
            if let Some(slot) = m.extra.get_mut(seq - 1) {
                std::mem::swap(&mut self.pos, &mut slot.pos);
                std::mem::swap(&mut self.max_ctx, &mut slot.max_ctx);
                std::mem::swap(&mut self.seq0_clean, &mut slot.clean);
                std::mem::swap(&mut self.kv, &mut slot.kv);
                std::mem::swap(&mut self.conv_states, &mut slot.conv_states);
                std::mem::swap(&mut self.gdn_ssm_states, &mut slot.gdn_ssm_states);
                std::mem::swap(&mut self.d_anchor_h, &mut slot.d_anchor_h);
                std::mem::swap(&mut self.d_anchor_taps, &mut slot.d_anchor_taps);
                if let Some(ref mut qsa) = self.qsa {
                    std::mem::swap(&mut qsa.kv, &mut slot.qsa_kv);
                }
                if let Some(ref mut ple) = self.ple {
                    ple.swap_slot(&mut slot.ple_prev_tokens, &mut slot.ple_conv_states);
                }
            }
        }
    }

    pub(super) fn swap_slot_with_zero(&mut self, seq: usize) {
        self.flush_pending_multi_gdn_commit();
        if let Some(ref mut st) = self.tree_state { st.d_multi_ptrs_seqs.clear(); }
        self.swap_slot_with_zero_raw(seq);
    }

    pub(super) fn take_gdn_pending_clearing_seq(&mut self, seq: usize) -> Option<crate::arch::standard_tree::PendingMultiGdn> {
        let mut pend = self.tree_state.as_mut().and_then(|st| st.gdn_pending.take());
        if let Some(ref mut p) = pend {
            for (i, &sq) in p.seqs.iter().enumerate() {
                if sq == seq {
                    p.acc_lens[i] = 0;
                    if seq == 0 {
                        p.path = None;
                    }
                }
            }
        }
        pend
    }

    pub(super) fn restore_gdn_pending(&mut self, pend: Option<crate::arch::standard_tree::PendingMultiGdn>) {
        if let Some(p) = pend {
            if let Some(ref mut st) = self.tree_state {
                st.gdn_pending = Some(p);
            }
        }
    }

    pub fn reset_seq(&mut self, seq: usize) {
        if let Some(tt) = self.tt_muse() {
            let _ = tt.reset_seq(seq);
            if seq == 0 {
                self.pos = 0;
            } else if let Some(ref mut m) = self.multi {
                if let Some(slot) = m.extra.get_mut(seq - 1) {
                    slot.pos = 0;
                }
            }
            return;
        }
        if let Some(tt) = self.tt_qwen4.clone() {
            let _ = tt.reset_seq(seq);
            self.tt_reset_ple_prev(seq);
            if seq == 0 {
                self.pos = 0;
            } else if let Some(ref mut m) = self.multi {
                if let Some(slot) = m.extra.get_mut(seq - 1) {
                    slot.pos = 0;
                }
            }
            return;
        }
        let saved = self.take_gdn_pending_clearing_seq(seq);
        if seq == 0 {
            self.reset();
            self.restore_gdn_pending(saved);
            return;
        }
        self.swap_slot_with_zero_raw(seq);
        self.reset();
        self.swap_slot_with_zero_raw(seq);
        self.restore_gdn_pending(saved);
    }

    pub fn prefill_seq(&mut self, seq: usize, tokens: &[i32]) -> Result<i32> {
        if let Some(tt) = self.tt_muse() {
            if tokens.is_empty() {
                anyhow::bail!("empty prompt");
            }
            let _ = tt.reset_seq(seq);
            let tok = tt.prefill(seq, tokens, 0).map_err(|e| anyhow::anyhow!("{e}"))?;
            if seq == 0 {
                self.pos = tokens.len();
            } else if let Some(ref mut m) = self.multi {
                if let Some(slot) = m.extra.get_mut(seq - 1) {
                    slot.pos = tokens.len();
                }
            }
            return Ok(tok);
        }
        if let Some(tt) = self.tt_qwen4.clone() {
            if tokens.is_empty() {
                anyhow::bail!("empty prompt");
            }
            let _ = tt.reset_seq(seq);
            self.tt_reset_ple_prev(seq);
            let ple_emb = self.tt_gather_ple_seq(seq, tokens);
            let tok = tt.prefill(seq, tokens, &ple_emb, 0).map_err(|e| anyhow::anyhow!("{e}"))?;
            if seq == 0 {
                self.pos = tokens.len();
            } else if let Some(ref mut m) = self.multi {
                if let Some(slot) = m.extra.get_mut(seq - 1) {
                    slot.pos = tokens.len();
                }
            }
            self.tt_advance_ple_prev(seq, tokens);
            return Ok(tok);
        }
        let saved = self.take_gdn_pending_clearing_seq(seq);
        if seq == 0 {
            let res = self.prefill(tokens);
            self.restore_gdn_pending(saved);
            return res;
        }
        self.swap_slot_with_zero_raw(seq);
        let res = self.prefill(tokens);
        self.swap_slot_with_zero_raw(seq);
        self.restore_gdn_pending(saved);
        res
    }

    pub fn prefill_tail_capture_seq(
        &mut self,
        seq: usize,
        tokens: &[i32],
        tail_window: usize,
    ) -> Result<(i32, Vec<f32>, usize)> {
        let (tok, _, tail_feats, tail_start) = self.prefill_sink_tail_capture_seq(seq, tokens, 0, tail_window)?;
        Ok((tok, tail_feats, tail_start))
    }

    pub fn prefill_sink_tail_capture_seq(
        &mut self,
        seq: usize,
        tokens: &[i32],
        sink_n: usize,
        tail_window: usize,
    ) -> Result<(i32, Vec<f32>, Vec<f32>, usize)> {
        if tail_window == 0 || self.anchor_tap_layers.is_empty() {
            let tok = self.prefill_seq(seq, tokens)?;
            return Ok((tok, Vec::new(), Vec::new(), tokens.len()));
        }
        if tokens.is_empty() {
            anyhow::bail!("empty prompt");
        }
        if seq != 0 {
            self.swap_slot_with_zero(seq);
        }
        let res = (|| -> Result<(i32, Vec<f32>, Vec<f32>, usize)> {
            self.reset();
            let total = tokens.len();
            let keep_sinks = if total > tail_window && sink_n > 0 && tail_window > sink_n {
                sink_n
            } else {
                0
            };
            let tail_cap = tail_window.saturating_sub(keep_sinks);
            let tail_start = total.saturating_sub(tail_cap);
            let tail_n = total - tail_start;
            let n_cap = self.anchor_tap_layers.len();
            let n_embd = self.cfg.n_embd;
            let mut sink_feats = if keep_sinks > 0 {
                vec![0.0f32; keep_sinks * n_cap * n_embd]
            } else {
                Vec::new()
            };
            let mut tail_feats = vec![0.0f32; tail_n * n_cap * n_embd];
            let mut off = 0usize;
            let taps_need_last = self.anchor_tap_layers.iter().any(|&lid| lid + 1 >= self.layers.len());
            while off < total {
                let chunk = (total - off).min(self.max_batch);
                let pos_ids: Vec<i32> = (off..off + chunk).map(|i| i as i32).collect();
                let is_last = off + chunk == total;
                let need_sink = keep_sinks > 0 && off < keep_sinks;
                let need_tail = off + chunk > tail_start;
                self.skip_last_layer_tail = if (need_sink || need_tail) && taps_need_last {
                    0
                } else if !is_last {
                    2
                } else {
                    1
                };
                if need_sink || need_tail {
                    let mut cap: Vec<(usize, Vec<f32>)> = self
                        .anchor_tap_layers
                        .iter()
                        .map(|&lid| (lid + 1, Vec::new()))
                        .collect();
                    self.forward_chunk_ext(Some(&tokens[off..off + chunk]), None, &pos_ids, off, None, Some(&mut cap), None)?;
                    if need_sink {
                        let s_end = keep_sinks.min(off + chunk);
                        for p in off..s_end {
                            let r = p - off;
                            let dst_base = p * n_cap * n_embd;
                            for (ci, (_, buf)) in cap.iter().enumerate() {
                                if buf.len() >= (r + 1) * n_embd {
                                    sink_feats[dst_base + ci * n_embd..dst_base + (ci + 1) * n_embd]
                                        .copy_from_slice(&buf[r * n_embd..(r + 1) * n_embd]);
                                }
                            }
                        }
                    }
                    if need_tail {
                        let r0 = tail_start.saturating_sub(off);
                        for r in r0..chunk {
                            let dst_tok = (off + r) - tail_start;
                            let dst_base = dst_tok * n_cap * n_embd;
                            for (ci, (_, buf)) in cap.iter().enumerate() {
                                if buf.len() >= (r + 1) * n_embd {
                                    tail_feats[dst_base + ci * n_embd..dst_base + (ci + 1) * n_embd]
                                        .copy_from_slice(&buf[r * n_embd..(r + 1) * n_embd]);
                                }
                            }
                        }
                        if is_last {
                            if let Some(ref mut dst) = self.d_anchor_taps {
                                let last_base = (tail_n - 1) * n_cap * n_embd;
                                let slice = &tail_feats[last_base..last_base + n_cap * n_embd];
                                let fb = unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, slice.len() * 4) };
                                dev_copy_from(dst, fb, Some(self.stream))?;
                            }
                        }
                    }
                } else {
                    self.forward_chunk_ext(Some(&tokens[off..off + chunk]), None, &pos_ids, off, None, None, None)?;
                }
                off += chunk;
                self.pos = off;
            }
            let last_chunk_len = ((total - 1) % self.max_batch) + 1;
            let tok = self.compute_last_logits_and_argmax(last_chunk_len - 1)?;
            Ok((tok, sink_feats, tail_feats, tail_start))
        })();
        if seq != 0 {
            self.swap_slot_with_zero(seq);
        }
        res
    }

    pub fn prefill_dstreamer_ring_seq<F>(
        &mut self,
        seq: usize,
        ds: &mut crate::DStreamerDrafter,
        tokens: &[i32],
        start_pos: usize,
        checkpoint_pos: Option<usize>,
        on_first: F,
    ) -> Result<(i32, Option<(crate::StdPrefixSnap, crate::dstreamer::DStreamerRingSnap)>)>
    where
        F: FnMut(&mut Self, i32) -> i32,
    {
        self.prefill_dstreamer_ring_seq_with_embeds(seq, ds, tokens, &[], start_pos, checkpoint_pos, on_first)
    }

    pub fn prefill_dstreamer_ring_seq_with_embeds<F>(
        &mut self,
        seq: usize,
        ds: &mut crate::DStreamerDrafter,
        tokens: &[i32],
        img_spans: &[(usize, &[f32])],
        start_pos: usize,
        checkpoint_pos: Option<usize>,
        mut on_first: F,
    ) -> Result<(i32, Option<(crate::StdPrefixSnap, crate::dstreamer::DStreamerRingSnap)>)>
    where
        F: FnMut(&mut Self, i32) -> i32,
    {
        if let Some(tt) = self.tt_qwen4.clone() {
            let total = tokens.len();
            if tokens.is_empty() || start_pos >= total {
                anyhow::bail!("invalid prefill range start_pos={start_pos} total={total}");
            }
            if start_pos == 0 {
                let _ = tt.reset_seq(seq);
                self.tt_reset_ple_prev(seq);
                ds.reset_ring_seq(seq);
            }
            let slice = &tokens[start_pos..];
            let ple_emb = self.tt_gather_ple_seq(seq, slice);
            let tok = if img_spans.is_empty() {
                tt.prefill(seq, slice, &ple_emb, start_pos).map_err(|e| anyhow::anyhow!("{e}"))?
            } else {
                let (img_pos, img_emb) = Self::tt_flatten_img_spans(self.cfg.n_embd, start_pos, total, img_spans);
                tt.prefill_embeds(seq, slice, &ple_emb, start_pos, &img_pos, &img_emb).map_err(|e| anyhow::anyhow!("{e}"))?
            };
            if seq == 0 {
                self.pos = total;
            } else if let Some(ref mut m) = self.multi {
                if let Some(slot) = m.extra.get_mut(seq - 1) {
                    slot.pos = total;
                }
            }
            self.tt_advance_ple_prev(seq, slice);
            return Ok((on_first(self, tok), None));
        }
        if img_spans.is_empty() {
            if let Some(tt) = self.tt_muse() {
                let total = tokens.len();
                if tokens.is_empty() || start_pos >= total {
                    anyhow::bail!("invalid prefill range start_pos={start_pos} total={total}");
                }
                if start_pos == 0 {
                    let _ = tt.reset_seq(seq);
                    ds.reset_ring_seq(seq);
                }
                let slice = &tokens[start_pos..];
                let tok = tt.prefill(seq, slice, start_pos).map_err(|e| anyhow::anyhow!("{e}"))?;
                if seq == 0 {
                    self.pos = total;
                } else if let Some(ref mut m) = self.multi {
                    if let Some(slot) = m.extra.get_mut(seq - 1) {
                        slot.pos = total;
                    }
                }
                return Ok((on_first(self, tok), None));
            }
        }
        let tail_window = ds.tap_ring_window();
        if tail_window == 0 || self.anchor_tap_layers.is_empty() {
            let tok = self.prefill_seq_with_embeds(seq, tokens, img_spans, None)?;
            return Ok((on_first(self, tok), None));
        }
        let total = tokens.len();
        if tokens.is_empty() || start_pos >= total {
            anyhow::bail!("invalid prefill range start_pos={start_pos} total={total}");
        }
        let saved_pending = self.take_gdn_pending_clearing_seq(seq);
        if seq != 0 {
            self.swap_slot_with_zero_raw(seq);
        }
        let res = (|| -> Result<(i32, Option<(crate::StdPrefixSnap, crate::dstreamer::DStreamerRingSnap)>)> {
            if start_pos == 0 {
                self.reset();
                ds.reset_ring_seq(seq);
            }
            let sink_n = crate::DStreamerDrafter::RING_SINK_N;
            let keep_sinks = if total > tail_window && sink_n > 0 && tail_window > sink_n {
                sink_n
            } else {
                0
            };
            let tail_cap = tail_window.saturating_sub(keep_sinks);
            let mut tail_start = total.saturating_sub(tail_cap);
            if let Some(cp) = checkpoint_pos {
                if cp > start_pos && cp < total {
                    tail_start = tail_start.min(cp.saturating_sub(tail_cap));
                }
            }
            let cap_layer_ids: Vec<usize> = self.anchor_tap_layers.iter().map(|&lid| lid + 1).collect();
            let taps_need_last = cap_layer_ids.iter().any(|&c| c >= self.layers.len());
            let n_cap = cap_layer_ids.len();
            let n_embd = self.cfg.n_embd;
            let mut early_first: Option<i32> = None;
            let mut saved_cp: Option<(crate::StdPrefixSnap, crate::dstreamer::DStreamerRingSnap)> = None;
            let mut off = start_pos;
            let mut last_chunk_len = 1usize;
            while off < total {
                let mut chunk = (total - off).min(self.max_batch);
                if let Some(cp) = checkpoint_pos {
                    if off < cp && off + chunk > cp {
                        chunk = cp - off;
                    }
                }
                let pos_ids: Vec<i32> = (off..off + chunk).map(|i| i as i32).collect();
                self.stage_embed_patches_for_chunk(off, chunk, img_spans);
                let is_last = off + chunk == total;
                let need_sink = keep_sinks > 0 && off < keep_sinks;
                let need_tail = off + chunk > tail_start;
                self.skip_last_layer_tail = if (need_sink || need_tail) && taps_need_last {
                    0
                } else if !is_last {
                    2
                } else {
                    1
                };
                if need_sink && !need_tail {
                    let s_keep = (keep_sinks - off).min(chunk);
                    if self.begin_prefill_dev_cap(&cap_layer_ids, 0, s_keep)? {
                        let run_res = self.forward_chunk_ext(Some(&tokens[off..off + chunk]), None, &pos_ids, off, None, None, None);
                        let cap_ptr = self.end_prefill_dev_cap();
                        run_res?;
                        ds.inject_ring_taps_dev_seq(seq, self.stream, cap_ptr, off, s_keep)?;
                    } else {
                        let mut cap: Vec<(usize, Vec<f32>)> = cap_layer_ids.iter().map(|&lid| (lid, Vec::new())).collect();
                        self.forward_chunk_ext(Some(&tokens[off..off + chunk]), None, &pos_ids, off, None, Some(&mut cap), None)?;
                        let mut feats = vec![0.0f32; s_keep * n_cap * n_embd];
                        for r in 0..s_keep {
                            let base = r * n_cap * n_embd;
                            for (ci, (_, buf)) in cap.iter().enumerate() {
                                if buf.len() >= (r + 1) * n_embd {
                                    feats[base + ci * n_embd..base + (ci + 1) * n_embd]
                                        .copy_from_slice(&buf[r * n_embd..(r + 1) * n_embd]);
                                }
                            }
                        }
                        ds.inject_ring_taps_seq(seq, self, &feats, off, s_keep)?;
                    }
                } else if need_tail && !need_sink {
                    let skip = tail_start.saturating_sub(off);
                    let keep = chunk - skip;
                    if self.begin_prefill_dev_cap(&cap_layer_ids, skip, keep)? {
                        let run_res = self.forward_chunk_ext(Some(&tokens[off..off + chunk]), None, &pos_ids, off, None, None, None);
                        let cap_ptr = self.end_prefill_dev_cap();
                        run_res?;
                        if is_last {
                            self.pos = off + chunk;
                            let t_arg = self.compute_last_logits_and_argmax(chunk - 1)?;
                            early_first = Some(on_first(self, t_arg));
                        }
                        ds.inject_ring_taps_dev_seq(seq, self.stream, cap_ptr, off + skip, keep)?;
                    } else {
                        let mut cap: Vec<(usize, Vec<f32>)> = cap_layer_ids.iter().map(|&lid| (lid, Vec::new())).collect();
                        self.forward_chunk_ext(Some(&tokens[off..off + chunk]), None, &pos_ids, off, None, Some(&mut cap), None)?;
                        if is_last {
                            self.pos = off + chunk;
                            let t_arg = self.compute_last_logits_and_argmax(chunk - 1)?;
                            early_first = Some(on_first(self, t_arg));
                        }
                        let mut feats = vec![0.0f32; keep * n_cap * n_embd];
                        for t in 0..keep {
                            let r = skip + t;
                            let base = t * n_cap * n_embd;
                            for (ci, (_, buf)) in cap.iter().enumerate() {
                                if buf.len() >= (r + 1) * n_embd {
                                    feats[base + ci * n_embd..base + (ci + 1) * n_embd]
                                        .copy_from_slice(&buf[r * n_embd..(r + 1) * n_embd]);
                                }
                            }
                        }
                        ds.inject_ring_taps_seq(seq, self, &feats, off + skip, keep)?;
                    }
                } else if need_sink && need_tail {
                    if self.begin_prefill_dev_cap(&cap_layer_ids, 0, chunk)? {
                        let run_res = self.forward_chunk_ext(Some(&tokens[off..off + chunk]), None, &pos_ids, off, None, None, None);
                        let cap_ptr = self.end_prefill_dev_cap();
                        run_res?;
                        if is_last {
                            self.pos = off + chunk;
                            let t_arg = self.compute_last_logits_and_argmax(chunk - 1)?;
                            early_first = Some(on_first(self, t_arg));
                        }
                        let s_keep = (keep_sinks - off).min(chunk);
                        ds.inject_ring_taps_dev_seq(seq, self.stream, cap_ptr, off, s_keep)?;
                        let skip = tail_start.saturating_sub(off);
                        let keep = chunk - skip;
                        let tail_ptr = unsafe { cap_ptr.add(skip * n_cap * n_embd) };
                        ds.inject_ring_taps_dev_seq(seq, self.stream, tail_ptr, off + skip, keep)?;
                    } else {
                        let mut cap: Vec<(usize, Vec<f32>)> = cap_layer_ids.iter().map(|&lid| (lid, Vec::new())).collect();
                        self.forward_chunk_ext(Some(&tokens[off..off + chunk]), None, &pos_ids, off, None, Some(&mut cap), None)?;
                        if is_last {
                            self.pos = off + chunk;
                            let t_arg = self.compute_last_logits_and_argmax(chunk - 1)?;
                            early_first = Some(on_first(self, t_arg));
                        }
                        let s_keep = (keep_sinks - off).min(chunk);
                        let mut s_feats = vec![0.0f32; s_keep * n_cap * n_embd];
                        for r in 0..s_keep {
                            let base = r * n_cap * n_embd;
                            for (ci, (_, buf)) in cap.iter().enumerate() {
                                if buf.len() >= (r + 1) * n_embd {
                                    s_feats[base + ci * n_embd..base + (ci + 1) * n_embd]
                                        .copy_from_slice(&buf[r * n_embd..(r + 1) * n_embd]);
                                }
                            }
                        }
                        ds.inject_ring_taps_seq(seq, self, &s_feats, off, s_keep)?;
                        let skip = tail_start.saturating_sub(off);
                        let keep = chunk - skip;
                        let mut t_feats = vec![0.0f32; keep * n_cap * n_embd];
                        for t in 0..keep {
                            let r = skip + t;
                            let base = t * n_cap * n_embd;
                            for (ci, (_, buf)) in cap.iter().enumerate() {
                                if buf.len() >= (r + 1) * n_embd {
                                    t_feats[base + ci * n_embd..base + (ci + 1) * n_embd]
                                        .copy_from_slice(&buf[r * n_embd..(r + 1) * n_embd]);
                                }
                            }
                        }
                        ds.inject_ring_taps_seq(seq, self, &t_feats, off + skip, keep)?;
                    }
                } else {
                    self.forward_chunk_ext(Some(&tokens[off..off + chunk]), None, &pos_ids, off, None, None, None)?;
                }
                off += chunk;
                self.pos = off;
                last_chunk_len = chunk;
                if checkpoint_pos == Some(off) && off < total && seq == 0 {
                    if let Ok(ts) = self.save_prefix_snapshot(&tokens[..off], std::ptr::null()) {
                        if let Some(rs) = ds.save_ring_snapshot(seq) {
                            saved_cp = Some((ts, rs));
                        }
                    }
                }
            }
            if let Some(first) = early_first {
                Ok((first, saved_cp))
            } else {
                let tok = self.compute_last_logits_and_argmax(last_chunk_len - 1)?;
                Ok((on_first(self, tok), saved_cp))
            }
        })();
        if seq != 0 {
            self.swap_slot_with_zero_raw(seq);
        }
        self.restore_gdn_pending(saved_pending);
        res
    }

    pub fn restore_prefix_seq(&mut self, seq: usize, snap: &crate::StdPrefixSnap) -> Result<()> {
        if self.tt_qwen4.is_some() || self.tt_muse().is_some() {
            anyhow::bail!("prefix snapshot unsupported on native tt engine");
        }
        if seq == 0 {
            return self.restore_prefix_snapshot(snap);
        }
        self.swap_slot_with_zero(seq);
        let res = self.restore_prefix_snapshot(snap);
        self.swap_slot_with_zero(seq);
        res
    }

    pub fn prefill_seq_chunk(&mut self, seq: usize, chunk_toks: &[i32], start_pos: usize, is_last: bool) -> Result<Option<i32>> {
        if chunk_toks.is_empty() {
            anyhow::bail!("empty prefill chunk");
        }
        if let Some(tt) = self.tt_muse() {
            if start_pos == 0 {
                let _ = tt.reset_seq(seq);
            }
            let tok = tt.prefill(seq, chunk_toks, start_pos).map_err(|e| anyhow::anyhow!("{e}"))?;
            let new_pos = start_pos + chunk_toks.len();
            if seq == 0 {
                self.pos = new_pos;
            } else if let Some(ref mut m) = self.multi {
                if let Some(slot) = m.extra.get_mut(seq - 1) {
                    slot.pos = new_pos;
                }
            }
            return Ok(if is_last { Some(tok) } else { None });
        }
        if let Some(tt) = self.tt_qwen4.clone() {
            if start_pos == 0 {
                let _ = tt.reset_seq(seq);
                self.tt_reset_ple_prev(seq);
            }
            let ple_emb = self.tt_gather_ple_seq(seq, chunk_toks);
            let tok = tt.prefill(seq, chunk_toks, &ple_emb, start_pos).map_err(|e| anyhow::anyhow!("{e}"))?;
            let new_pos = start_pos + chunk_toks.len();
            if seq == 0 {
                self.pos = new_pos;
            } else if let Some(ref mut m) = self.multi {
                if let Some(slot) = m.extra.get_mut(seq - 1) {
                    slot.pos = new_pos;
                }
            }
            self.tt_advance_ple_prev(seq, chunk_toks);
            return Ok(if is_last { Some(tok) } else { None });
        }
        let saved = self.take_gdn_pending_clearing_seq(seq);
        if seq != 0 {
            self.swap_slot_with_zero_raw(seq);
        }
        let res = (|| -> Result<Option<i32>> {
            if start_pos == 0 {
                self.reset();
            }
            let pos_ids: Vec<i32> = (start_pos..start_pos + chunk_toks.len()).map(|i| i as i32).collect();
            self.skip_last_layer_tail = if is_last { 0 } else { 2 };
            self.forward_chunk_ext(Some(chunk_toks), None, &pos_ids, start_pos, None, None, None)?;
            self.pos = start_pos + chunk_toks.len();
            if is_last {
                let tok = self.compute_last_logits_and_argmax(chunk_toks.len() - 1)?;
                Ok(Some(tok))
            } else {
                Ok(None)
            }
        })();
        if seq != 0 {
            self.swap_slot_with_zero_raw(seq);
        }
        self.restore_gdn_pending(saved);
        res
    }

    pub fn prefill_seq_with_prefix(&mut self, seq: usize, tokens: &[i32], snap: &crate::StdPrefixSnap) -> Result<i32> {
        if seq == 0 {
            self.restore_prefix_snapshot(snap)?;
            let (t, _, _, _) = self.prefill_from_pos_with_mtp(None, tokens, snap.tokens.len(), None, None, None)?;
            return Ok(t);
        }
        self.swap_slot_with_zero(seq);
        let res = (|| -> Result<i32> {
            self.restore_prefix_snapshot(snap)?;
            let (t, _, _, _) = self.prefill_from_pos_with_mtp(None, tokens, snap.tokens.len(), None, None, None)?;
            Ok(t)
        })();
        self.swap_slot_with_zero(seq);
        res
    }

    pub fn step_seq(&mut self, seq: usize, tok: i32) -> Result<i32> {
        if let Some(tt) = self.tt_muse() {
            let pos = self.seq_pos(seq);
            let next = tt.step_decode(seq, tok, pos).map_err(|e| anyhow::anyhow!("{e}"))?;
            if seq == 0 {
                self.pos = pos + 1;
            } else if let Some(ref mut m) = self.multi {
                if let Some(slot) = m.extra.get_mut(seq - 1) {
                    slot.pos = pos + 1;
                }
            }
            return Ok(next);
        }
        if let Some(tt) = self.tt_qwen4.clone() {
            let pos = self.seq_pos(seq);
            let ple_emb = self.tt_gather_ple_seq(seq, &[tok]);
            let next = tt.step_decode(seq, tok, pos, &ple_emb).map_err(|e| anyhow::anyhow!("{e}"))?;
            if seq == 0 {
                self.pos = pos + 1;
            } else if let Some(ref mut m) = self.multi {
                if let Some(slot) = m.extra.get_mut(seq - 1) {
                    slot.pos = pos + 1;
                }
            }
            self.tt_advance_ple_prev(seq, &[tok]);
            return Ok(next);
        }
        if seq == 0 {
            return self.step(tok);
        }
        self.step_multi(&[seq], &[tok]).map(|v| v[0])
    }

    pub(super) fn multi_head_x_ptr(&self) -> *const f32 {
        let skip_out_norm = self.hc.as_ref().map(|h| h.out_norm.is_some()).unwrap_or(false);
        let from_proj = self.multi.as_ref().map(|m| m.logits_from_proj_out).unwrap_or(false);
        match crate::arch::lm_screen::select_head_x_source(skip_out_norm, from_proj, self.rot_lm_head, self.hadamard.is_some()) {
            crate::arch::lm_screen::HeadXSource::Cur => self.cur.ptr as *const f32,
            crate::arch::lm_screen::HeadXSource::ProjOut => self.proj_out.ptr as *const f32,
            crate::arch::lm_screen::HeadXSource::NormBuf => self.norm_buf.ptr as *const f32,
            crate::arch::lm_screen::HeadXSource::RotBuf => self.rot_buf.ptr as *const f32,
        }
    }

    pub(super) fn materialize_logits_multi_if_screened(&mut self) -> Result<()> {
        let need_mat = self.multi.as_ref().map(|m| m.logits_screened).unwrap_or(false);
        if !need_mat {
            return Ok(());
        }
        let b = self.multi.as_ref().map(|m| m.last_b).unwrap_or(0);
        if b > 0 {
            let s = self.stream;
            let head_x_ptr = self.multi_head_x_ptr();
            let logits_ptr = self.multi.as_ref().unwrap().logits_multi.ptr as *mut f32;
            if let Some(ref head) = self.lm_head {
                head.matmul(s, head_x_ptr, self.xq_buf.ptr, logits_ptr, b)?;
                unsafe { rad_hip::hipStreamSynchronize(s) };
            }
        }
        if let Some(ref mut m) = self.multi {
            m.logits_screened = false;
        }
        Ok(())
    }

    pub fn sample_multi_logits_gpu_batch(
        &mut self,
        items: &[(usize, f32, i32, f32, f32, u64)],
    ) -> Result<Vec<i32>> {
        if self.tt_qwen4.is_some() || self.tt_muse().is_some() {
            anyhow::bail!("sample_multi_logits_gpu_batch unsupported on native tt engine");
        }
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let (last_b, screened, args_ptr, logits_ptr) = {
            let m = self.multi.as_ref().ok_or_else(|| anyhow::anyhow!("multi state not enabled"))?;
            (m.last_b, m.logits_screened, m.d_args_multi.ptr as *mut i32, m.logits_multi.ptr as *const f32)
        };
        for &(idx, ..) in items {
            if idx >= last_b {
                anyhow::bail!("sample_multi idx {idx} out of range ({last_b})");
            }
        }
        let s = self.stream;
        let vocab = self.cfg.vocab_size;
        let mut fast_ok = false;
        if screened && !cfg!(target_os = "macos") && self.can_screen_lm_head(1) {
            if let Some(ref head) = self.lm_head {
                if items.len() >= 2 && items.len() <= 256 {
                    let mut row_idxs = Vec::with_capacity(items.len());
                    let mut temps = Vec::with_capacity(items.len());
                    let mut top_ks = Vec::with_capacity(items.len());
                    let mut top_ps = Vec::with_capacity(items.len());
                    let mut min_ps = Vec::with_capacity(items.len());
                    let mut seeds = Vec::with_capacity(items.len());
                    for &(idx, temp, top_k, top_p, min_p, seed) in items {
                        row_idxs.push(idx as i32);
                        temps.push(temp);
                        top_ks.push(top_k);
                        top_ps.push(top_p);
                        min_ps.push(min_p);
                        seeds.push(seed);
                    }
                    let rc = unsafe {
                        ops_ext::rad_llm_lm_head_screen_sample_multi(
                            s,
                            head.w.ptr as *const u8,
                            8,
                            self.xq_buf.ptr as *const core::ffi::c_void,
                            vocab as i32,
                            self.cfg.n_embd as i32,
                            self.cfg.final_logit_softcap,
                            row_idxs.as_ptr(),
                            temps.as_ptr(),
                            top_ks.as_ptr(),
                            top_ps.as_ptr(),
                            min_ps.as_ptr(),
                            seeds.as_ptr(),
                            items.len() as i32,
                            args_ptr,
                        )
                    };
                    if rc == 0 {
                        fast_ok = true;
                    }
                }
                if !fast_ok {
                    let mut all_ok = true;
                    for &(idx, temp, top_k, top_p, min_p, seed) in items {
                        let rc = unsafe {
                            ops_ext::rad_llm_lm_head_screen_sample(
                                s,
                                head.w.ptr as *const u8,
                                8,
                                self.xq_buf.ptr as *const core::ffi::c_void,
                                std::ptr::null(),
                                vocab as i32,
                                self.cfg.n_embd as i32,
                                1,
                                -1,
                                idx as i32,
                                self.cfg.final_logit_softcap,
                                temp,
                                top_k,
                                top_p,
                                min_p,
                                seed,
                                args_ptr.add(idx),
                                std::ptr::null_mut(),
                            )
                        };
                        if rc != 0 {
                            all_ok = false;
                            break;
                        }
                    }
                    fast_ok = all_ok;
                }
            }
        }
        if !fast_ok {
            self.materialize_logits_multi_if_screened()?;
            for &(idx, temp, top_k, top_p, min_p, seed) in items {
                unsafe {
                    ops_ext::rad_llm_sample_topk_topp(
                        s,
                        logits_ptr.add(idx * vocab),
                        args_ptr.add(idx),
                        vocab as i32,
                        1,
                        temp,
                        top_k,
                        top_p,
                        min_p,
                        seed,
                    );
                }
            }
        }
        unsafe { rad_hip::hipStreamSynchronize(s); }
        let mut all_toks = vec![0i32; last_b];
        let raw = unsafe { std::slice::from_raw_parts_mut(all_toks.as_mut_ptr() as *mut u8, last_b * 4) };
        let rc = unsafe { rad_hip::hipMemcpy(raw.as_mut_ptr() as *mut core::ffi::c_void, args_ptr as *const core::ffi::c_void, last_b * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST) };
        if rc != rad_hip::HIP_SUCCESS {
            anyhow::bail!("hipMemcpy d_args_multi sample failed rc={rc}");
        }
        Ok(items.iter().map(|&(idx, ..)| all_toks[idx]).collect())
    }

    pub fn copy_logits_multi(&mut self, idx: usize) -> Result<Vec<f32>> {
        if self.tt_qwen4.is_some() || self.tt_muse().is_some() {
            anyhow::bail!("copy_logits_multi unsupported on native tt engine");
        }
        self.materialize_logits_multi_if_screened()?;
        let m = self.multi.as_ref().ok_or_else(|| anyhow::anyhow!("multi not enabled"))?;
        if idx >= m.last_b {
            anyhow::bail!("logits idx {idx} out of range ({})", m.last_b);
        }
        let mut out = vec![0.0f32; self.cfg.vocab_size];
        let bytes = out.len() * 4;
        let src = unsafe { (m.logits_multi.ptr as *const u8).add(idx * bytes) as *const core::ffi::c_void };
        let rc = unsafe { rad_hip::hipMemcpy(out.as_mut_ptr() as *mut core::ffi::c_void, src, bytes, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST) };
        if rc != rad_hip::HIP_SUCCESS {
            anyhow::bail!("hipMemcpy logits_multi failed rc={rc}");
        }
        Ok(out)
    }

    pub(super) fn slot_kv_ptrs(&self, seq: usize, kv_idx: usize) -> (*mut u16, *mut u16) {
        let kv_l = if seq == 0 {
            &self.kv[kv_idx]
        } else {
            &self.multi.as_ref().unwrap().extra[seq - 1].kv[kv_idx]
        };
        (kv_l.k.ptr as *mut u16, kv_l.v.ptr as *mut u16)
    }

    pub(super) fn slot_qsa_ptrs(&self, seq: usize, kv_idx: usize) -> Option<(*mut u16, *mut u16)> {
        let qkv_opt = if seq == 0 {
            self.qsa.as_ref()?.kv.get(kv_idx)?
        } else {
            self.multi.as_ref()?.extra.get(seq - 1)?.qsa_kv.get(kv_idx)?
        };
        qkv_opt.as_ref().map(|k| (k.k_raw.ptr as *mut u16, k.k_pool.ptr as *mut u16))
    }

    pub(super) fn slot_conv_ptr(&self, seq: usize, li: usize) -> Option<*mut f32> {
        let opt = if seq == 0 {
            &self.conv_states[li]
        } else {
            &self.multi.as_ref().unwrap().extra[seq - 1].conv_states[li]
        };
        opt.as_ref().map(|b| b.ptr as *mut f32)
    }

    pub(super) fn slot_gdn_ssm_ptr(&self, seq: usize, li: usize) -> Option<*mut f32> {
        let opt = if seq == 0 {
            &self.gdn_ssm_states[li]
        } else {
            &self.multi.as_ref().unwrap().extra[seq - 1].gdn_ssm_states[li]
        };
        opt.as_ref().map(|b| b.ptr as *mut f32)
    }

    pub fn step_multi(&mut self, seqs: &[usize], toks: &[i32]) -> Result<Vec<i32>> {
        self.step_multi_sampled(seqs, toks, &[])
    }

    pub fn step_multi_sampled(
        &mut self,
        seqs: &[usize],
        toks: &[i32],
        sample_cfgs: &[Option<(f32, i32, f32, f32, u64)>],
    ) -> Result<Vec<i32>> {
        self.flush_pending_multi_gdn_commit();
        let b = seqs.len();
        if b == 0 || b != toks.len() {
            anyhow::bail!("invalid step_multi batch {b}");
        }
        if let Some(tt) = self.tt_muse() {
            if b == 1 {
                return Ok(vec![self.step_seq(seqs[0], toks[0])?]);
            }
            let max_s = self.multi.as_ref().map(|m| m.max_seqs).unwrap_or(1);
            for &sq in seqs {
                if sq >= max_s {
                    anyhow::bail!("seq {sq} >= max_seqs {max_s}");
                }
            }
            let mut seq_ids_i32 = Vec::with_capacity(b);
            let mut poss_i32 = Vec::with_capacity(b);
            for &sq in seqs {
                seq_ids_i32.push(sq as i32);
                poss_i32.push(self.seq_pos(sq) as i32);
            }
            let out_toks = tt
                .step_decode_batch(&seq_ids_i32, toks, &poss_i32)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            for &sq in seqs {
                if sq == 0 {
                    self.pos += 1;
                } else if let Some(ref mut m) = self.multi {
                    m.extra[sq - 1].pos += 1;
                }
            }
            return Ok(out_toks);
        }
        if let Some(tt) = self.tt_qwen4.clone() {
            if b == 1 {
                return Ok(vec![self.step_seq(seqs[0], toks[0])?]);
            }
            let max_s = self.multi.as_ref().map(|m| m.max_seqs).unwrap_or(1);
            for &sq in seqs {
                if sq >= max_s {
                    anyhow::bail!("seq {sq} >= max_seqs {max_s}");
                }
            }
            let mut seq_ids_i32 = Vec::with_capacity(b);
            let mut poss_i32 = Vec::with_capacity(b);
            let ple_dim = self.tt_ple_dim();
            let mut ple_batch = if ple_dim > 0 {
                let mut v = Vec::<u16>::with_capacity(b * ple_dim);
                unsafe {
                    v.set_len(b * ple_dim);
                }
                v
            } else {
                Vec::new()
            };
            for (u, (&sq, &tk)) in seqs.iter().zip(toks.iter()).enumerate() {
                seq_ids_i32.push(sq as i32);
                poss_i32.push(self.seq_pos(sq) as i32);
                if ple_dim > 0 {
                    self.tt_gather_ple_seq_into(sq, &[tk], &mut ple_batch[u * ple_dim..(u + 1) * ple_dim]);
                }
            }
            let out_toks = tt
                .step_decode_batch(&seq_ids_i32, toks, &poss_i32, &ple_batch)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            for (&sq, &tk) in seqs.iter().zip(toks.iter()) {
                if sq == 0 {
                    self.pos += 1;
                } else if let Some(ref mut m) = self.multi {
                    m.extra[sq - 1].pos += 1;
                }
                self.tt_advance_ple_prev(sq, &[tk]);
            }
            return Ok(out_toks);
        }
        let want_fused_sample = sample_cfgs.len() == b && sample_cfgs.iter().any(|c| c.is_some());
        if b == 1 && seqs[0] == 0 && !want_fused_sample {
            return Ok(vec![self.step(toks[0])?]);
        }
        let max_s = self.multi.as_ref().map(|m| m.max_seqs).unwrap_or(1);
        for &sq in seqs {
            if sq >= max_s {
                anyhow::bail!("seq {sq} >= max_seqs {max_s}");
            }
        }
        for &sq in seqs {
            self.mark_slot_dirty(sq);
        }
        let positions: Vec<i32> = seqs.iter().map(|&sq| self.seq_pos(sq) as i32).collect();
        let s = self.stream;
        let tok_bytes = unsafe { std::slice::from_raw_parts(toks.as_ptr() as *const u8, b * 4) };
        let pos_bytes = unsafe { std::slice::from_raw_parts(positions.as_ptr() as *const u8, b * 4) };
        dev_copy_from(&mut self.d_toks, tok_bytes, Some(s))?;
        dev_copy_from(&mut self.d_pos, pos_bytes, Some(s))?;
        dev_copy_from(&mut self.d_kv_pos, pos_bytes, Some(s))?;

        if let Some(ref mut ple) = self.ple {
            for (u, (&sq, &tk)) in seqs.iter().zip(toks.iter()).enumerate() {
                if sq == 0 {
                    ple.fill_multi_slot(u, tk, None);
                } else if let Some(ref mut m) = self.multi {
                    ple.fill_multi_slot(u, tk, Some(&mut m.extra[sq - 1].ple_prev_tokens));
                }
            }
            ple.upload_multi_emb(s, b)?;
        }

        let (logits_ptr, args_ptr) = {
            let m = self.multi.as_mut().unwrap();
            m.last_b = b;
            m.logits_screened = false;
            m.logits_from_proj_out = false;
            (m.logits_multi.ptr as *mut f32, m.d_args_multi.ptr as *mut i32)
        };

        let no_graph = std::env::var("RAD_NO_GRAPH").map(|v| v == "1").unwrap_or(false);
        let dh_multi_ok = matches!(self.cfg.head_dim, 64 | 128 | 256);
        let canonical_graph = (2..=16).contains(&b);
        let can_graph = !cfg!(target_os = "macos")
            && !no_graph
            && self.tp_world <= 1
            && canonical_graph
            && (self.kv_tq_bits > 0 || dh_multi_ok)
            && !self.layers.iter().any(|l| matches!(l.attn, StdAttn::ShortConv(_)) || matches!(l.ffn, StdFfn::Moe(_)));

        let use_qsa_sparse = self
            .qsa
            .as_ref()
            .map(|q| positions.iter().any(|&p| (p as usize) >= q.top_k_blocks * q.kpool))
            .unwrap_or(false);
        let skip_rescore = want_fused_sample && !cfg!(target_os = "macos") && self.can_screen_lm_head(b) && b <= 256;
        let mut ran_graph = false;
        let mut screened_ok = false;
        if can_graph {
            let mut key_seqs = seqs.to_vec();
            if skip_rescore {
                key_seqs.push(usize::MAX);
            }
            let seq_key = (key_seqs, use_qsa_sparse);
            let have_graph = self.multi.as_ref().map(|m| m.multi_graphs.iter().any(|(k, qs, _, _)| *k == seq_key.0 && *qs == seq_key.1)).unwrap_or(false);
            let failed = self.multi.as_ref().map(|m| m.multi_graph_failed.iter().any(|k| *k == seq_key)).unwrap_or(false);
            let warmed = self.multi.as_ref().map(|m| m.multi_graph_warmed.iter().any(|k| *k == seq_key)).unwrap_or(false);
            if !have_graph && !failed {
                if !warmed {
                    self.multi.as_mut().unwrap().multi_graph_warmed.push(seq_key.clone());
                    screened_ok = self.enqueue_multi_body_ex(s, seqs, &positions, use_qsa_sparse, logits_ptr, args_ptr, skip_rescore)?;
                    ran_graph = true;
                } else {
                    unsafe { rad_hip::hipStreamSynchronize(s) };
                    let mut cap_res: Option<bool> = None;
                    let cap = unsafe {
                        rad_hip::CapturedGraph::capture(|gs| {
                            if let Ok(scr) = self.enqueue_multi_body_ex(gs, seqs, &positions, use_qsa_sparse, logits_ptr, args_ptr, skip_rescore) {
                                cap_res = Some(scr);
                            }
                        })
                    };
                    let m = self.multi.as_mut().unwrap();
                    if let (Some(scr), Ok(g)) = (cap_res, cap) {
                        if m.multi_graphs.len() >= 24 {
                            m.multi_graphs.remove(0);
                        }
                        m.multi_graphs.push((seq_key.0.clone(), seq_key.1, scr, g));
                    } else {
                        m.multi_graph_failed.push(seq_key.clone());
                    }
                }
            }
            if !ran_graph {
                if let Some((_, _, scr, ref g)) = self.multi.as_ref().unwrap().multi_graphs.iter().find(|(k, qs, _, _)| *k == seq_key.0 && *qs == seq_key.1) {
                    g.launch_on(s).map_err(rad_hip::HipFail)?;
                    screened_ok = *scr;
                    ran_graph = true;
                }
            }
        }
        if !ran_graph {
            screened_ok = self.enqueue_multi_body_ex(s, seqs, &positions, use_qsa_sparse, logits_ptr, args_ptr, skip_rescore)?;
        }
        if screened_ok {
            if let Some(ref mut m) = self.multi {
                m.logits_screened = true;
            }
        }
        if want_fused_sample {
            let mut fused_ok = false;
            if screened_ok && !cfg!(target_os = "macos") {
                if let Some(ref head) = self.lm_head {
                    let mut row_idxs = Vec::with_capacity(b);
                    let mut temps = Vec::with_capacity(b);
                    let mut top_ks = Vec::with_capacity(b);
                    let mut top_ps = Vec::with_capacity(b);
                    let mut min_ps = Vec::with_capacity(b);
                    let mut seeds = Vec::with_capacity(b);
                    for (idx, cfg_opt) in sample_cfgs.iter().enumerate() {
                        row_idxs.push(idx as i32);
                        if let Some((temp, top_k, top_p, min_p, seed)) = *cfg_opt {
                            temps.push(temp);
                            top_ks.push(top_k);
                            top_ps.push(top_p);
                            min_ps.push(min_p);
                            seeds.push(seed);
                        } else {
                            temps.push(0.0);
                            top_ks.push(0);
                            top_ps.push(1.0);
                            min_ps.push(0.0);
                            seeds.push(0);
                        }
                    }
                    let rc = unsafe {
                        ops_ext::rad_llm_lm_head_screen_sample_multi(
                            s,
                            head.w.ptr as *const u8,
                            8,
                            self.xq_buf.ptr as *const core::ffi::c_void,
                            self.cfg.vocab_size as i32,
                            self.cfg.n_embd as i32,
                            self.cfg.final_logit_softcap,
                            row_idxs.as_ptr(),
                            temps.as_ptr(),
                            top_ks.as_ptr(),
                            top_ps.as_ptr(),
                            min_ps.as_ptr(),
                            seeds.as_ptr(),
                            b as i32,
                            args_ptr,
                        )
                    };
                    if rc == 0 {
                        fused_ok = true;
                    }
                }
            }
            if !fused_ok {
                self.materialize_logits_multi_if_screened()?;
                let vocab = self.cfg.vocab_size;
                for (idx, cfg_opt) in sample_cfgs.iter().enumerate() {
                    if let Some((temp, top_k, top_p, min_p, seed)) = *cfg_opt {
                        unsafe {
                            ops_ext::rad_llm_sample_topk_topp(
                                s,
                                (logits_ptr as *const f32).add(idx * vocab),
                                args_ptr.add(idx),
                                vocab as i32,
                                1,
                                temp,
                                top_k,
                                top_p,
                                min_p,
                                seed,
                            );
                        }
                    } else if skip_rescore {
                        unsafe {
                            ops::rad_softcap_argmax_batch(
                                s,
                                logits_ptr.add(idx * vocab),
                                self.cfg.final_logit_softcap,
                                vocab as i32,
                                vocab as i32,
                                args_ptr.add(idx),
                                1,
                            );
                        }
                    }
                }
            }
        }
        unsafe {
            rad_hip::hipStreamSynchronize(s);
        }
        let mut out_toks = vec![0i32; b];
        let raw = unsafe { std::slice::from_raw_parts_mut(out_toks.as_mut_ptr() as *mut u8, b * 4) };
        let rc = unsafe { rad_hip::hipMemcpy(raw.as_mut_ptr() as *mut core::ffi::c_void, args_ptr as *const core::ffi::c_void, b * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST) };
        if rc != rad_hip::HIP_SUCCESS {
            anyhow::bail!("hipMemcpy d_args_multi failed rc={rc}");
        }
        for &sq in seqs {
            if sq == 0 {
                self.pos += 1;
            } else if let Some(ref mut m) = self.multi {
                m.extra[sq - 1].pos += 1;
            }
        }
        Ok(out_toks)
    }

    pub fn warm_multi_graphs(&mut self, sizes: &[usize]) {
        if cfg!(target_os = "macos") || std::env::var("RAD_NO_GRAPH").map(|v| v == "1").unwrap_or(false) {
            return;
        }
        let max_s = self.multi.as_ref().map(|m| m.max_seqs).unwrap_or(1);
        for &sz in sizes {
            if sz < 2 || sz > max_s || sz > 16 {
                continue;
            }
            let seqs: Vec<usize> = (0..sz).collect();
            let toks = vec![1i32; sz];
            for &sq in &seqs {
                self.reset_seq(sq);
            }
            let _ = self.step_multi(&seqs, &toks);
            let _ = self.step_multi(&seqs, &toks);
            for &sq in &seqs {
                self.reset_seq(sq);
            }
        }
    }

    fn enqueue_multi_body_ex(
        &self,
        s: rad_hip::HipStream,
        seqs: &[usize],
        positions: &[i32],
        use_qsa_sparse: bool,
        logits_ptr: *mut f32,
        args_ptr: *mut i32,
        skip_rescore: bool,
    ) -> Result<bool> {
        let b = seqs.len();
        let _bf16_guard = if b >= 128 { Some(crate::arch::standard_multi_spec::Bf16SuppressGuard::enter()) } else { None };
        let n_embd = self.cfg.n_embd as i32;
        let neox = if self.cfg.rope_neox { 1 } else { 0 };
        let act_i = self.cfg.act_kind as i32;

        self.embed_tokens_into_dev_on(s, self.d_toks.ptr as *const i32, self.cur.ptr as *mut f32, b)?;
        unsafe {
            if self.inv_embd {
                if let Some(ref h) = self.hadamard {
                    ops_ext::rad_llm_fwht(s, self.cur.ptr as *const f32, h.signs_ptr(self.cfg.n_embd), self.cur.ptr as *mut f32, n_embd, b as i32, h.block_size as i32, h.inv_mode(), 0, 0, 0);
                }
            }
        }

        if let Some(ref hc) = self.hc {
            hc.init_from_embd(s, &self.cur, b)?;
        }

        let mut has_pending_res = false;
        let mut pending_post_ffn: *const f32 = std::ptr::null();
        let mut hc_next_norm_done = false;
        let mut hc_next_pre_attn_done = false;
        let q_stride = self.cfg.n_head * self.cfg.head_dim;
        let kv_stride = self.cfg.n_head_kv * self.cfg.head_dim;

        for li in 0..self.layers.len() {
            let global_li = self.layer_offset + li;
            if let (Some(ref hc), Some(ref ple)) = (&self.hc, &self.ple) {
                if let Some(pidx) = ple.layer_slot_idx(global_li) {
                    let mut conv_ptrs: Vec<*mut f32> = Vec::with_capacity(b);
                    for &sq in seqs {
                        let ptr = if sq == 0 {
                            ple.layers[pidx].conv_state.ptr as *mut f32
                        } else {
                            self.multi.as_ref().unwrap().extra[sq - 1].ple_conv_states[pidx].ptr as *mut f32
                        };
                        conv_ptrs.push(ptr);
                    }
                    ple.apply_multi(s, global_li, &hc.streams, self.xq_buf.ptr, &conv_ptrs, self.cfg.rms_eps)?;
                }
            }
            let kv_idx = if self.kv.len() == 1 { 0 } else { li };
            let is_swa = self.cfg.layer_is_swa.get(global_li).copied().unwrap_or(false);
            let layer_swa = if is_swa { self.cfg.swa_window as i32 } else { 0 };
            let no_rope = self.cfg.layer_no_rope.get(global_li).copied().unwrap_or(false);
            let layer_rope_dim = if no_rope {
                0
            } else if !is_swa && self.cfg.rope_full_head_split {
                self.cfg.rope_dim_full as i32
            } else {
                self.cfg.rope_dim as i32
            };
            let layer_neox = if !is_swa && self.cfg.rope_full_head_split { 2 } else { neox };
            let layer_theta = if is_swa { self.cfg.rope_theta_local } else { self.cfg.rope_theta };

            let ffn_q8_ready;
            let ffn_rot_fused;
            {
                let layer = &self.layers[li];
                let attn_rot_in = match &layer.attn {
                    StdAttn::ShortConv(sc) => sc.rot_in,
                    StdAttn::Gqa(gqa) => gqa.rot_in,
                    StdAttn::Gdn(gdn) => gdn.rot_in,
                    StdAttn::Mla(_) | StdAttn::Dsv41(_) => false,
                };
                let attn_needs_q8 = match &layer.attn {
                    StdAttn::ShortConv(sc) => matches!(sc.in_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0),
                    StdAttn::Gqa(gqa) => matches!(gqa.wq.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) || self.qsa.is_some(),
                    StdAttn::Gdn(gdn) => matches!(gdn.wqkv.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0),
                    StdAttn::Mla(_) => true,
                    StdAttn::Dsv41(_) => false,
                };
                let delta_ptr = if has_pending_res { self.proj_out.ptr as *const f32 } else { std::ptr::null() };
                let post_ptr = if has_pending_res { pending_post_ffn } else { std::ptr::null() };
                #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
                let mut attn_rot_done = false;
                #[cfg(target_os = "macos")]
                if b <= 32 && attn_rot_in && (n_embd & 1023) == 0 && n_embd <= 8192 {
                    if let Some(ref h) = self.hadamard {
                        if h.block_size == 1024 && !h.signs_after {
                            let wn = if matches!(layer.attn, StdAttn::Gdn(_)) { 1 } else { 0 };
                            unsafe { ops_ext::rad_llm_post_res_rmsnorm_fwht(s, self.cur.ptr as *mut f32, delta_ptr, post_ptr, layer.attn_norm.ptr as *const f32, h.signs_ptr(self.cfg.n_embd), self.norm_buf.ptr as *mut f32, self.rot_buf.ptr as *mut f32, n_embd, b as i32, self.cfg.rms_eps, self.cfg.norm_weight_offset, wn); }
                            attn_rot_done = true;
                        }
                    }
                }
                let mut hc_attn_q8_ready = false;
                if let Some(ref hc) = self.hc {
                    if hc_next_pre_attn_done {
                        hc_attn_q8_ready = true;
                        hc_next_pre_attn_done = false;
                    } else if hc_next_norm_done {
                        hc_attn_q8_ready = hc.pre_sublayer_from_normed(s, li, false, &self.norm_buf, self.xq_buf.ptr, b, attn_needs_q8 && !attn_rot_in)?;
                        hc_next_norm_done = false;
                    } else {
                        hc_attn_q8_ready = hc.pre_sublayer(s, li, false, &self.norm_buf, self.xq_buf.ptr, b, self.cfg.rms_eps, self.cfg.norm_weight_offset, attn_needs_q8 && !attn_rot_in)?;
                    }
                } else if !attn_rot_done {
                    unsafe { ops_ext::rad_llm_post_res_rmsnorm_q8(s, self.cur.ptr as *mut f32, delta_ptr, post_ptr, layer.attn_norm.ptr as *const f32, self.norm_buf.ptr as *mut f32, self.xq_buf.ptr, n_embd, b as i32, self.cfg.rms_eps, self.cfg.norm_weight_offset, self.post_norm_flag()); }
                }
                let attn_x_ptr = if attn_rot_done {
                    self.rot_buf.ptr as *const f32
                } else if attn_rot_in {
                    if let Some(ref h) = self.hadamard {
                        unsafe { ops_ext::rad_llm_fwht(s, self.norm_buf.ptr as *const f32, h.signs_ptr(self.cfg.n_embd), self.rot_buf.ptr as *mut f32, n_embd, b as i32, h.block_size as i32, h.fwd_mode(), 0, 0, 0); }
                        self.rot_buf.ptr as *const f32
                    } else {
                        self.norm_buf.ptr as *const f32
                    }
                } else {
                    self.norm_buf.ptr as *const f32
                };
                if attn_needs_q8 && !hc_attn_q8_ready {
                    unsafe { ops::rad_quantize_q8_1(s, attn_x_ptr, self.xq_buf.ptr, n_embd, b as i32); }
                }
                has_pending_res = false;
                pending_post_ffn = std::ptr::null();

                match &layer.attn {
                    StdAttn::ShortConv(sc) => {
                        sc.in_proj.matmul_prequant(s, self.xq_buf.ptr, attn_x_ptr, self.bcx_buf.ptr as *mut f32, b)?;
                        let sc_dim = sc.out_proj.n_in;
                        for (u, &sq) in seqs.iter().enumerate() {
                            let st_ptr = self.slot_conv_ptr(sq, li).ok_or_else(|| anyhow::anyhow!("missing conv state"))?;
                            unsafe {
                                ops_ext::rad_llm_lfm_shortconv(
                                    s,
                                    (self.bcx_buf.ptr as *const f32).add(u * sc_dim * 3),
                                    sc.conv_w.ptr as *const f32,
                                    st_ptr,
                                    (self.attn_out.ptr as *mut f32).add(u * sc_dim),
                                    self.xq_buf.ptr,
                                    sc_dim as i32,
                                    sc.l_cache as i32,
                                    1,
                                    0,
                                );
                            }
                        }
                        if sc.rot_o {
                            if let Some(ref h) = self.hadamard {
                                unsafe { ops_ext::rad_llm_fwht(s, self.attn_out.ptr as *const f32, h.signs_ptr(sc.out_proj.n_in), self.rot_buf.ptr as *mut f32, sc.out_proj.n_in as i32, b as i32, h.block_size as i32, h.fwd_mode(), 0, 0, 0); }
                                sc.out_proj.matmul(s, self.rot_buf.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                            } else {
                                sc.out_proj.matmul(s, self.attn_out.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                            }
                        } else {
                            sc.out_proj.matmul(s, self.attn_out.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                        }
                    }
                    StdAttn::Gdn(gdn) => {
                        let max_pair_b = if cfg!(target_os = "macos") { 64 } else if gdn.wqkv.fmt == LinearFormat::Q8_0 { 64 } else { 8 };
                        let mut gdn_pair_done = false;
                        if b >= 1 && b <= max_pair_b && matches!(gdn.wqkv.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && gdn.wqkv.fmt == gdn.wgate.fmt && gdn.wqkv.bias.is_none() && gdn.wgate.bias.is_none() {
                            let k_arg = if gdn.wqkv.fmt == LinearFormat::Q8_0 { -(gdn.wqkv.n_in as i32) } else { gdn.wqkv.n_in as i32 };
                            gdn_pair_done = unsafe { ops_ext::rad_llm_pair_q4_b14(s, gdn.wqkv.w.ptr as *const u8, gdn.wgate.w.ptr as *const u8, self.xq_buf.ptr, self.bcx_buf.ptr as *mut f32, self.gdn_z_buf.ptr as *mut f32, gdn.wqkv.n_out as i32, gdn.wgate.n_out as i32, k_arg, b as i32) == 0 };
                        }
                        if !gdn_pair_done {
                            gdn.wqkv.matmul_prequant(s, self.xq_buf.ptr, attn_x_ptr, self.bcx_buf.ptr as *mut f32, b)?;
                            gdn.wgate.matmul_prequant(s, self.xq_buf.ptr, attn_x_ptr, self.gdn_z_buf.ptr as *mut f32, b)?;
                        }
                        let max_ab_b = if cfg!(target_os = "macos") { 1024 } else { 16 };
                        let mut ab_done = false;
                        if b >= 2 && b <= max_ab_b && gdn.walpha.fmt == LinearFormat::F32 && gdn.wbeta.fmt == LinearFormat::F32 && gdn.walpha.bias.is_none() && gdn.wbeta.bias.is_none() {
                            ab_done = unsafe {
                                ops_ext::rad_llm_gemv_f16_pair_b4(s, gdn.walpha.w.ptr as *const f32, gdn.wbeta.w.ptr as *const f32, self.norm_buf.ptr as *const f32, self.gdn_alpha_buf.ptr as *mut f32, self.gdn_beta_buf.ptr as *mut f32, gdn.walpha.n_out as i32, gdn.wbeta.n_out as i32, gdn.walpha.n_in as i32, b as i32) == 0
                            };
                        }
                        if !ab_done {
                            gdn.walpha.matmul(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, self.gdn_alpha_buf.ptr as *mut f32, b)?;
                            gdn.wbeta.matmul(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, self.gdn_beta_buf.ptr as *mut f32, b)?;
                        }
                        let conv_dim = gdn.n_k_heads * gdn.head_dim * 2 + gdn.n_v_heads * gdn.head_dim;
                        let v_dim = gdn.n_v_heads * gdn.head_dim;
                        #[cfg(target_os = "macos")]
                        let fuse_gdn_fwht = gdn.rot_o && gdn.head_dim == 128 && (gdn.n_v_heads & 7) == 0 && self.hadamard.as_ref().map(|h| h.block_size == 1024).unwrap_or(false);
                        #[cfg(not(target_os = "macos"))]
                        let fuse_gdn_fwht = false;
                        if !fuse_gdn_fwht {
                            let mut c_ptrs: Vec<*mut f32> = Vec::with_capacity(b);
                            let mut s_ptrs: Vec<*mut f32> = Vec::with_capacity(b);
                            for &sq in seqs {
                                c_ptrs.push(self.slot_conv_ptr(sq, li).ok_or_else(|| anyhow::anyhow!("missing gdn conv"))?);
                                s_ptrs.push(self.slot_gdn_ssm_ptr(sq, li).ok_or_else(|| anyhow::anyhow!("missing gdn ssm"))?);
                            }
                            let gdn_eps = if self.cfg.arch_name.contains("qwen4") { -self.cfg.rms_eps } else { self.cfg.rms_eps };
                            unsafe {
                                ops_ext::rad_llm_gdn_conv_silu_multi(
                                    s,
                                    self.bcx_buf.ptr as *const f32,
                                    gdn.conv_w.ptr as *const f32,
                                    c_ptrs.as_ptr(),
                                    self.gdn_qkv_conv_buf.ptr as *mut f32,
                                    conv_dim as i32,
                                    gdn.d_conv as i32,
                                    b as i32,
                                );
                                ops_ext::rad_llm_gdn_recur_norm_gate_multi(
                                    s,
                                    self.gdn_qkv_conv_buf.ptr as *const f32,
                                    self.gdn_z_buf.ptr as *const f32,
                                    self.gdn_alpha_buf.ptr as *const f32,
                                    self.gdn_beta_buf.ptr as *const f32,
                                    gdn.ssm_a.ptr as *const f32,
                                    gdn.ssm_dt.ptr as *const f32,
                                    gdn.ssm_norm.ptr as *const f32,
                                    s_ptrs.as_ptr(),
                                    self.attn_out.ptr as *mut f32,
                                    if gdn.v_grouped { -(gdn.n_k_heads as i32) } else { gdn.n_k_heads as i32 },
                                    gdn.n_v_heads as i32,
                                    gdn.head_dim as i32,
                                    b as i32,
                                    gdn_eps,
                                );
                            }
                        } else {
                            for (u, &sq) in seqs.iter().enumerate() {
                                let c_st = self.slot_conv_ptr(sq, li).ok_or_else(|| anyhow::anyhow!("missing gdn conv"))?;
                                let s_st = self.slot_gdn_ssm_ptr(sq, li).ok_or_else(|| anyhow::anyhow!("missing gdn ssm"))?;
                                unsafe {
                                    ops_ext::rad_llm_gdn_conv_silu(
                                        s,
                                        (self.bcx_buf.ptr as *const f32).add(u * conv_dim),
                                        gdn.conv_w.ptr as *const f32,
                                        c_st,
                                        (self.gdn_qkv_conv_buf.ptr as *mut f32).add(u * conv_dim),
                                        conv_dim as i32,
                                        gdn.d_conv as i32,
                                        1,
                                    );
                                    #[cfg(target_os = "macos")]
                                    {
                                        let h = self.hadamard.as_ref().unwrap();
                                        let rep = if h.gdn_v_grouped { gdn.n_v_heads / gdn.n_k_heads.max(1) } else { 1 };
                                        ops_ext::rad_llm_gdn_recur_norm_gate_fwht(
                                            s,
                                            (self.gdn_qkv_conv_buf.ptr as *const f32).add(u * conv_dim),
                                            (self.gdn_z_buf.ptr as *const f32).add(u * v_dim),
                                            (self.gdn_alpha_buf.ptr as *const f32).add(u * gdn.n_v_heads),
                                            (self.gdn_beta_buf.ptr as *const f32).add(u * gdn.n_v_heads),
                                            gdn.ssm_a.ptr as *const f32,
                                            gdn.ssm_dt.ptr as *const f32,
                                            gdn.ssm_norm.ptr as *const f32,
                                            s_st,
                                            (self.attn_out.ptr as *mut f32).add(u * v_dim),
                                            h.signs_ptr(gdn.wo.n_in),
                                            (self.rot_buf.ptr as *mut f32).add(u * v_dim),
                                            gdn.n_k_heads as i32,
                                            gdn.n_v_heads as i32,
                                            gdn.head_dim as i32,
                                            1,
                                            rep as i32,
                                            self.cfg.rms_eps,
                                        );
                                    }
                                    #[cfg(not(target_os = "macos"))]
                                    {
                                        let _ = (v_dim, s_st);
                                    }
                                }
                            }
                        }
                        let wo_in = if fuse_gdn_fwht {
                            self.rot_buf.ptr as *const f32
                        } else if gdn.rot_o {
                            if let Some(ref h) = self.hadamard {
                                let rep = if h.gdn_v_grouped { gdn.n_v_heads / gdn.n_k_heads.max(1) } else { 1 };
                                unsafe { ops_ext::rad_llm_fwht(s, self.attn_out.ptr as *const f32, h.signs_ptr(gdn.wo.n_in), self.rot_buf.ptr as *mut f32, gdn.wo.n_in as i32, b as i32, h.block_size as i32, h.fwd_mode(), gdn.head_dim as i32, gdn.n_k_heads as i32, rep as i32); }
                                self.rot_buf.ptr as *const f32
                            } else {
                                self.attn_out.ptr as *const f32
                            }
                        } else {
                            self.attn_out.ptr as *const f32
                        };
                        gdn.wo.matmul(s, wo_in, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                    }
                    StdAttn::Gqa(gqa) => {
                        let q_proj_dst = if gqa.q_has_gate { self.q_full_buf.ptr as *mut f32 } else { self.q_buf.ptr as *mut f32 };
                        let max_qkv_b = if cfg!(target_os = "macos") { 64 } else if gqa.wq.fmt == LinearFormat::Q8_0 { 16 } else { 8 };
                        let min_qkv_b = if gqa.wq.fmt == LinearFormat::Q8_0 { 1 } else { 2 };
                        let mut qkv_done = false;
                        if b >= min_qkv_b && b <= max_qkv_b && matches!(gqa.wq.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && gqa.wq.fmt == gqa.wk.fmt && gqa.wq.fmt == gqa.wv.fmt && gqa.wq.bias.is_none() && gqa.wk.bias.is_none() && gqa.wv.bias.is_none() {
                            let k_arg = if gqa.wq.fmt == LinearFormat::Q8_0 { -(gqa.wq.n_in as i32) } else { gqa.wq.n_in as i32 };
                            qkv_done = unsafe { ops_ext::rad_llm_qkv_q4_b4(s, gqa.wq.w.ptr as *const u8, gqa.wk.w.ptr as *const u8, gqa.wv.w.ptr as *const u8, self.xq_buf.ptr, q_proj_dst, self.k_buf.ptr as *mut f32, self.v_buf.ptr as *mut f32, gqa.wq.n_out as i32, gqa.wk.n_out as i32, k_arg, b as i32) == 0 };
                        }
                        if !qkv_done {
                            gqa.wq.matmul_prequant(s, self.xq_buf.ptr, attn_x_ptr, q_proj_dst, b)?;
                            gqa.wk.matmul_prequant(s, self.xq_buf.ptr, attn_x_ptr, self.k_buf.ptr as *mut f32, b)?;
                            gqa.wv.matmul_prequant(s, self.xq_buf.ptr, attn_x_ptr, self.v_buf.ptr as *mut f32, b)?;
                        }
                        if gqa.q_has_gate {
                            unsafe { ops_ext::rad_llm_q_gate_split(s, self.q_full_buf.ptr as *const f32, self.q_buf.ptr as *mut f32, self.head_gate_buf.ptr as *mut f32, self.cfg.n_head as i32, self.cfg.head_dim as i32, b as i32); }
                        }
                        if let Some(ref ag) = gqa.attn_gate {
                            ag.matmul_prequant(s, self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.head_gate_buf.ptr as *mut f32, b)?;
                        }
                        let qn_ptr = layer.q_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                        let kn_ptr = layer.k_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                        let qsa_layer_ok = layer_swa == 0
                            && self.qsa.as_ref().map(|q| q.has_layer(li, kv_idx)).unwrap_or(false);
                        let mut qsa_ran = false;
                        if qsa_layer_ok {
                            let qsa = self.qsa.as_ref().unwrap();
                            qsa.run_multi_proj(s, li, self.xq_buf.ptr, attn_x_ptr, b, use_qsa_sparse)?;
                        }
                        if self.kv_tq_bits > 0 && b <= 256 {
                            let (kc0, vc0) = self.slot_kv_ptrs(seqs[0], kv_idx);
                            let mut k_ptrs: Vec<*mut u32> = Vec::with_capacity(b);
                            let mut v_ptrs: Vec<*mut u32> = Vec::with_capacity(b);
                            let mut kc_ptrs: Vec<*const u32> = Vec::with_capacity(b);
                            let mut vc_ptrs: Vec<*const u32> = Vec::with_capacity(b);
                            for &sq in seqs {
                                let (kc, vc) = self.slot_kv_ptrs(sq, kv_idx);
                                k_ptrs.push(kc as *mut u32);
                                v_ptrs.push(vc as *mut u32);
                                kc_ptrs.push(kc as *const u32);
                                vc_ptrs.push(vc as *const u32);
                            }
                            unsafe {
                                ops_ext::rad_llm_qk_norm_rope_kv(
                                    s,
                                    self.q_buf.ptr as *mut f32,
                                    self.k_buf.ptr as *mut f32,
                                    self.v_buf.ptr as *const f32,
                                    qn_ptr,
                                    kn_ptr,
                                    kc0,
                                    vc0,
                                    self.d_pos.ptr as *const i32,
                                    self.d_kv_pos.ptr as *const i32,
                                    b as i32,
                                    self.cfg.n_head as i32,
                                    self.cfg.n_head_kv as i32,
                                    self.cfg.head_dim as i32,
                                    layer_rope_dim,
                                    self.max_ctx as i32,
                                    layer_theta,
                                    self.cfg.rms_eps,
                                    layer_neox,
                                    self.cfg.norm_weight_offset,
                                    0,
                                );
                                ops_ext::rad_llm_tq_store_kv_multi(
                                    s,
                                    self.k_buf.ptr as *const f32,
                                    self.v_buf.ptr as *const f32,
                                    k_ptrs.as_ptr(),
                                    v_ptrs.as_ptr(),
                                    self.d_kv_pos.ptr as *const i32,
                                    b as i32,
                                    self.cfg.n_head_kv as i32,
                                    self.cfg.head_dim as i32,
                                    self.kv_tq_bits,
                                );
                            }
                            if qsa_layer_ok && use_qsa_sparse {
                                let qsa = self.qsa.as_ref().unwrap();
                                let mut all_ok = true;
                                for (u, &sq) in seqs.iter().enumerate() {
                                    if let Some((kr, kp)) = self.slot_qsa_ptrs(sq, kv_idx) {
                                        if qsa.run_multi_slot_select(
                                            s, li, kr, kp, self.slot_max_ctx(sq), u,
                                            self.d_pos.ptr as *const i32, self.d_kv_pos.ptr as *const i32,
                                            layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset,
                                        ) && unsafe {
                                            qsa.run_sparse_tq(
                                                s,
                                                (self.q_buf.ptr as *const f32).add(u * q_stride),
                                                kc_ptrs[u],
                                                vc_ptrs[u],
                                                std::ptr::null(),
                                                (self.attn_out.ptr as *mut f32).add(u * q_stride),
                                                (self.d_kv_pos.ptr as *const i32).add(u),
                                                0,
                                                1,
                                                self.cfg.n_head as i32,
                                                self.cfg.n_head_kv as i32,
                                                self.cfg.head_dim as i32,
                                                self.cfg.attn_logit_softcap,
                                                self.kv_tq_bits,
                                                false,
                                            )
                                        } {
                                            continue;
                                        }
                                    }
                                    all_ok = false;
                                    break;
                                }
                                qsa_ran = all_ok;
                            } else if qsa_layer_ok {
                                let qsa = self.qsa.as_ref().unwrap();
                                let mut kr_ptrs: Vec<*mut u16> = Vec::with_capacity(b);
                                let mut kp_ptrs: Vec<*mut u16> = Vec::with_capacity(b);
                                let mut offs_i: Vec<i32> = Vec::with_capacity(b);
                                let mut lens_i: Vec<i32> = Vec::with_capacity(b);
                                let mut all_ptrs = true;
                                for (u, &sq) in seqs.iter().enumerate() {
                                    if let Some((kr, kp)) = self.slot_qsa_ptrs(sq, kv_idx) {
                                        kr_ptrs.push(kr);
                                        kp_ptrs.push(kp);
                                        offs_i.push(u as i32);
                                        lens_i.push(1);
                                    } else {
                                        all_ptrs = false;
                                        break;
                                    }
                                }
                                let mut caps_u: Vec<u64> = Vec::with_capacity(b);
                                for &sq in seqs {
                                    caps_u.push(self.slot_max_ctx(sq) as u64);
                                }
                                let all_same_ctx = seqs.iter().all(|&sq| self.slot_max_ctx(sq) == self.max_ctx);
                                let mut batched_qsa = all_ptrs && qsa.run_multi_prep_k_dev_caps(
                                    s, li, kr_ptrs.as_ptr(), kp_ptrs.as_ptr(), &offs_i, &lens_i, caps_u.as_ptr(),
                                    self.d_pos.ptr as *const i32, self.d_kv_pos.ptr as *const i32,
                                    b as i32, layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset,
                                );
                                if !batched_qsa && all_ptrs && all_same_ctx {
                                    batched_qsa = qsa.run_multi_prep_k_dev(
                                        s, li, kr_ptrs.as_ptr(), kp_ptrs.as_ptr(), &offs_i, &lens_i,
                                        self.d_pos.ptr as *const i32, self.d_kv_pos.ptr as *const i32,
                                        b as i32, layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset,
                                    );
                                }
                                if !batched_qsa {
                                    for (u, &sq) in seqs.iter().enumerate() {
                                        if let Some((kr, kp)) = self.slot_qsa_ptrs(sq, kv_idx) {
                                            let _ = qsa.run_multi_slot_prep_only(
                                                s, li, kr, kp, self.slot_max_ctx(sq), u,
                                                self.d_pos.ptr as *const i32, self.d_kv_pos.ptr as *const i32,
                                                layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset,
                                            );
                                        }
                                    }
                                }
                            }
                            if !qsa_ran {
                                unsafe {
                                    ops_ext::rad_llm_gqa_decode_tq_multi(
                                        s,
                                        self.q_buf.ptr as *const f32,
                                        kc_ptrs.as_ptr(),
                                        vc_ptrs.as_ptr(),
                                        self.attn_out.ptr as *mut f32,
                                        self.d_kv_pos.ptr as *const i32,
                                        b as i32,
                                        self.cfg.n_head as i32,
                                        self.cfg.n_head_kv as i32,
                                        self.cfg.head_dim as i32,
                                        layer_swa,
                                        self.cfg.attn_logit_softcap,
                                        self.kv_tq_bits,
                                    );
                                }
                            }
                        } else if self.kv_tq_bits == 0 && b <= 256 && matches!(self.cfg.head_dim, 64 | 128 | 256) {
                            let (kc0, vc0) = self.slot_kv_ptrs(seqs[0], kv_idx);
                            let mut k_ptrs: Vec<*mut u16> = Vec::with_capacity(b);
                            let mut v_ptrs: Vec<*mut u16> = Vec::with_capacity(b);
                            let mut kc_ptrs: Vec<*const u16> = Vec::with_capacity(b);
                            let mut vc_ptrs: Vec<*const u16> = Vec::with_capacity(b);
                            for &sq in seqs {
                                let (kc, vc) = self.slot_kv_ptrs(sq, kv_idx);
                                k_ptrs.push(kc);
                                v_ptrs.push(vc);
                                kc_ptrs.push(kc as *const u16);
                                vc_ptrs.push(vc as *const u16);
                            }
                            let swa_ring_active = is_swa && self.swa_ring_cap() > 0 && self.swa_ring_cap() < self.max_ctx;
                            let mut offs_ring = Vec::new();
                            let mut lens_ring = Vec::new();
                            let mut p0_ring = Vec::new();
                            if swa_ring_active {
                                offs_ring = (0..b as i32).collect();
                                lens_ring = vec![1i32; b];
                                let caps_ring: Vec<i32> = seqs.iter().map(|&sq| self.slot_max_ctx(sq) as i32).collect();
                                p0_ring = vec![0i32; b];
                                unsafe {
                                    ops_ext::rad_llm_qk_norm_rope_kv_multi(
                                        s,
                                        self.q_buf.ptr as *mut f32,
                                        self.k_buf.ptr as *mut f32,
                                        self.v_buf.ptr as *const f32,
                                        qn_ptr,
                                        kn_ptr,
                                        k_ptrs.as_ptr(),
                                        v_ptrs.as_ptr(),
                                        offs_ring.as_ptr(),
                                        lens_ring.as_ptr(),
                                        caps_ring.as_ptr(),
                                        self.d_pos.ptr as *const i32,
                                        self.d_kv_pos.ptr as *const i32,
                                        b as i32,
                                        1,
                                        self.cfg.n_head as i32,
                                        self.cfg.n_head_kv as i32,
                                        self.cfg.head_dim as i32,
                                        layer_rope_dim,
                                        layer_theta,
                                        self.cfg.rms_eps,
                                        layer_neox,
                                        self.cfg.norm_weight_offset,
                                        1,
                                    );
                                }
                            } else {
                                unsafe {
                                    ops_ext::rad_llm_qk_norm_rope_kv(
                                        s,
                                        self.q_buf.ptr as *mut f32,
                                        self.k_buf.ptr as *mut f32,
                                        self.v_buf.ptr as *const f32,
                                        qn_ptr,
                                        kn_ptr,
                                        kc0,
                                        vc0,
                                        self.d_pos.ptr as *const i32,
                                        self.d_kv_pos.ptr as *const i32,
                                        b as i32,
                                        self.cfg.n_head as i32,
                                        self.cfg.n_head_kv as i32,
                                        self.cfg.head_dim as i32,
                                        layer_rope_dim,
                                        self.max_ctx as i32,
                                        layer_theta,
                                        self.cfg.rms_eps,
                                        layer_neox,
                                        self.cfg.norm_weight_offset,
                                        0,
                                    );
                                    ops_ext::rad_llm_kv_store_f16_multi(
                                        s,
                                        self.k_buf.ptr as *const f32,
                                        self.v_buf.ptr as *const f32,
                                        k_ptrs.as_ptr(),
                                        v_ptrs.as_ptr(),
                                        self.d_kv_pos.ptr as *const i32,
                                        b as i32,
                                        self.cfg.n_head_kv as i32,
                                        self.cfg.head_dim as i32,
                                        self.max_ctx as i32,
                                    );
                                }
                            }
                            if qsa_layer_ok && use_qsa_sparse {
                                let qsa = self.qsa.as_ref().unwrap();
                                let mut all_ok = true;
                                for (u, &sq) in seqs.iter().enumerate() {
                                    if let Some((kr, kp)) = self.slot_qsa_ptrs(sq, kv_idx) {
                                        if qsa.run_multi_slot_select(
                                            s, li, kr, kp, self.slot_max_ctx(sq), u,
                                            self.d_pos.ptr as *const i32, self.d_kv_pos.ptr as *const i32,
                                            layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset,
                                        ) && unsafe {
                                            qsa.run_sparse_f16_ctx(
                                                s,
                                                (self.q_buf.ptr as *const f32).add(u * q_stride),
                                                kc_ptrs[u],
                                                vc_ptrs[u],
                                                std::ptr::null(),
                                                (self.attn_out.ptr as *mut f32).add(u * q_stride),
                                                (self.d_kv_pos.ptr as *const i32).add(u),
                                                0,
                                                1,
                                                self.cfg.n_head as i32,
                                                self.cfg.n_head_kv as i32,
                                                self.cfg.head_dim as i32,
                                                self.slot_max_ctx(sq),
                                                self.cfg.attn_logit_softcap,
                                                false,
                                            )
                                        } {
                                            continue;
                                        }
                                    }
                                    all_ok = false;
                                    break;
                                }
                                qsa_ran = all_ok;
                            } else if qsa_layer_ok {
                                let qsa = self.qsa.as_ref().unwrap();
                                let mut kr_ptrs: Vec<*mut u16> = Vec::with_capacity(b);
                                let mut kp_ptrs: Vec<*mut u16> = Vec::with_capacity(b);
                                let mut offs_i: Vec<i32> = Vec::with_capacity(b);
                                let mut lens_i: Vec<i32> = Vec::with_capacity(b);
                                let mut all_ptrs = true;
                                for (u, &sq) in seqs.iter().enumerate() {
                                    if let Some((kr, kp)) = self.slot_qsa_ptrs(sq, kv_idx) {
                                        kr_ptrs.push(kr);
                                        kp_ptrs.push(kp);
                                        offs_i.push(u as i32);
                                        lens_i.push(1);
                                    } else {
                                        all_ptrs = false;
                                        break;
                                    }
                                }
                                let mut caps_u: Vec<u64> = Vec::with_capacity(b);
                                for &sq in seqs {
                                    caps_u.push(self.slot_max_ctx(sq) as u64);
                                }
                                let all_same_ctx = seqs.iter().all(|&sq| self.slot_max_ctx(sq) == self.max_ctx);
                                let mut batched_qsa = all_ptrs && qsa.run_multi_prep_k_dev_caps(
                                    s, li, kr_ptrs.as_ptr(), kp_ptrs.as_ptr(), &offs_i, &lens_i, caps_u.as_ptr(),
                                    self.d_pos.ptr as *const i32, self.d_kv_pos.ptr as *const i32,
                                    b as i32, layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset,
                                );
                                if !batched_qsa && all_ptrs && all_same_ctx {
                                    batched_qsa = qsa.run_multi_prep_k_dev(
                                        s, li, kr_ptrs.as_ptr(), kp_ptrs.as_ptr(), &offs_i, &lens_i,
                                        self.d_pos.ptr as *const i32, self.d_kv_pos.ptr as *const i32,
                                        b as i32, layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset,
                                    );
                                }
                                if !batched_qsa {
                                    for (u, &sq) in seqs.iter().enumerate() {
                                        if let Some((kr, kp)) = self.slot_qsa_ptrs(sq, kv_idx) {
                                            let _ = qsa.run_multi_slot_prep_only(
                                                s, li, kr, kp, self.slot_max_ctx(sq), u,
                                                self.d_pos.ptr as *const i32, self.d_kv_pos.ptr as *const i32,
                                                layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset,
                                            );
                                        }
                                    }
                                }
                            }
                            if !qsa_ran {
                                unsafe {
                                    if swa_ring_active {
                                        ops_ext::rad_llm_gqa_tree_dpos_multi(
                                            s,
                                            self.q_buf.ptr as *const f32,
                                            kc_ptrs.as_ptr(),
                                            vc_ptrs.as_ptr(),
                                            offs_ring.as_ptr(),
                                            lens_ring.as_ptr(),
                                            p0_ring.as_ptr(),
                                            std::ptr::null(),
                                            self.attn_out.ptr as *mut f32,
                                            self.d_kv_pos.ptr as *const i32,
                                            b as i32,
                                            1,
                                            self.cfg.n_head as i32,
                                            self.cfg.n_head_kv as i32,
                                            self.cfg.head_dim as i32,
                                            layer_swa,
                                            self.cfg.attn_logit_softcap,
                                            1,
                                        );
                                    } else {
                                        ops_ext::rad_llm_gqa_decode_f16_multi(
                                            s,
                                            self.q_buf.ptr as *const f32,
                                            kc_ptrs.as_ptr(),
                                            vc_ptrs.as_ptr(),
                                            self.attn_out.ptr as *mut f32,
                                            self.d_kv_pos.ptr as *const i32,
                                            b as i32,
                                            self.cfg.n_head as i32,
                                            self.cfg.n_head_kv as i32,
                                            self.cfg.head_dim as i32,
                                            self.max_ctx as i32,
                                            layer_swa,
                                            self.cfg.attn_logit_softcap,
                                        );
                                    }
                                }
                            }
                        } else {
                            for (u, &sq) in seqs.iter().enumerate() {
                                let (kc, vc) = self.slot_kv_ptrs(sq, kv_idx);
                                let p_u = positions[u];
                                let slot_cap = self.slot_max_ctx(sq) as i32;
                                unsafe {
                                    let store_f16 = if self.kv_tq_bits > 0 { 0 } else { 1 };
                                    ops_ext::rad_llm_qk_norm_rope_kv(
                                        s,
                                        (self.q_buf.ptr as *mut f32).add(u * q_stride),
                                        (self.k_buf.ptr as *mut f32).add(u * kv_stride),
                                        (self.v_buf.ptr as *const f32).add(u * kv_stride),
                                        qn_ptr,
                                        kn_ptr,
                                        kc,
                                        vc,
                                        (self.d_pos.ptr as *const i32).add(u),
                                        (self.d_kv_pos.ptr as *const i32).add(u),
                                        1,
                                        self.cfg.n_head as i32,
                                        self.cfg.n_head_kv as i32,
                                        self.cfg.head_dim as i32,
                                        layer_rope_dim,
                                        slot_cap,
                                        layer_theta,
                                        self.cfg.rms_eps,
                                        layer_neox,
                                        self.cfg.norm_weight_offset,
                                        store_f16,
                                    );
                                    if self.kv_tq_bits > 0 {
                                        ops_ext::rad_llm_tq_store_kv(
                                            s,
                                            (self.k_buf.ptr as *const f32).add(u * kv_stride),
                                            (self.v_buf.ptr as *const f32).add(u * kv_stride),
                                            kc as *mut u32,
                                            vc as *mut u32,
                                            (self.d_kv_pos.ptr as *const i32).add(u),
                                            1,
                                            self.cfg.n_head_kv as i32,
                                            self.cfg.head_dim as i32,
                                            self.kv_tq_bits,
                                        );
                                        ops_ext::rad_llm_gqa_decode_tq(
                                            s,
                                            (self.q_buf.ptr as *const f32).add(u * q_stride),
                                            kc as *const u32,
                                            vc as *const u32,
                                            (self.attn_out.ptr as *mut f32).add(u * q_stride),
                                            p_u + 1,
                                            self.cfg.n_head as i32,
                                            self.cfg.n_head_kv as i32,
                                            self.cfg.head_dim as i32,
                                            layer_swa,
                                            self.cfg.attn_logit_softcap,
                                            self.kv_tq_bits,
                                        );
                                    } else {
                                        ops_ext::rad_llm_gqa_decode(
                                            s,
                                            (self.q_buf.ptr as *const f32).add(u * q_stride),
                                            kc as *const u16,
                                            vc as *const u16,
                                            (self.attn_out.ptr as *mut f32).add(u * q_stride),
                                            p_u + 1,
                                            self.cfg.n_head as i32,
                                            self.cfg.n_head_kv as i32,
                                            self.cfg.head_dim as i32,
                                            slot_cap,
                                            layer_swa,
                                            self.cfg.attn_logit_softcap,
                                        );
                                    }
                                }
                            }
                        }
                        #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
                        let mut gqa_rot_fused = false;
                        if gqa.q_has_gate {
                            #[cfg(target_os = "macos")]
                            if gqa.rot_o && (gqa.wo.n_in & 1023) == 0 && gqa.wo.n_in == q_stride {
                                if let Some(ref h) = self.hadamard {
                                    if h.block_size == 1024 && !h.signs_after {
                                        unsafe { ops_ext::rad_llm_elem_gate_mul_fwht(s, self.attn_out.ptr as *const f32, self.head_gate_buf.ptr as *const f32, h.signs_ptr(gqa.wo.n_in), self.rot_buf.ptr as *mut f32, gqa.wo.n_in as i32, b as i32); }
                                        gqa_rot_fused = true;
                                    }
                                }
                            }
                            if !gqa_rot_fused {
                                unsafe { ops_ext::rad_llm_elem_gate_mul(s, self.attn_out.ptr as *mut f32, self.head_gate_buf.ptr as *const f32, q_stride as i32, b as i32); }
                            }
                        } else if let Some(ref ag) = gqa.attn_gate {
                            if ag.n_out == q_stride {
                                unsafe { ops_ext::rad_llm_elem_gate_mul(s, self.attn_out.ptr as *mut f32, self.head_gate_buf.ptr as *const f32, q_stride as i32, b as i32); }
                            } else {
                                unsafe { ops_ext::rad_llm_head_gate_mul(s, self.attn_out.ptr as *mut f32, self.head_gate_buf.ptr as *const f32, self.xq_buf.ptr, self.cfg.n_head as i32, self.cfg.head_dim as i32, b as i32, 0); }
                            }
                        }
                        if gqa_rot_fused {
                            gqa.wo.matmul(s, self.rot_buf.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                        } else if gqa.rot_o {
                            if let Some(ref h) = self.hadamard {
                                unsafe { ops_ext::rad_llm_fwht(s, self.attn_out.ptr as *const f32, h.signs_ptr(gqa.wo.n_in), self.rot_buf.ptr as *mut f32, gqa.wo.n_in as i32, b as i32, h.block_size as i32, h.fwd_mode(), 0, 0, 0); }
                                gqa.wo.matmul(s, self.rot_buf.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                            } else {
                                gqa.wo.matmul(s, self.attn_out.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                            }
                        } else {
                            gqa.wo.matmul(s, self.attn_out.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                        }
                    }
                    StdAttn::Mla(mla_a) => {
                        mla::mla_project_qkv(s, mla_a, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, self.q_buf.ptr as *mut f32, self.k_buf.ptr as *mut f32, self.v_buf.ptr as *mut f32, b, self.cfg.n_head, self.cfg.rms_eps)?;
                        let qn_ptr = layer.q_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                        let kn_ptr = layer.k_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                        let qsa_layer_ok = false;
                        let mut qsa_ran = false;
                        if self.kv_tq_bits > 0 && b <= 256 {
                            let (kc0, vc0) = self.slot_kv_ptrs(seqs[0], kv_idx);
                            let mut k_ptrs: Vec<*mut u32> = Vec::with_capacity(b);
                            let mut v_ptrs: Vec<*mut u32> = Vec::with_capacity(b);
                            let mut kc_ptrs: Vec<*const u32> = Vec::with_capacity(b);
                            let mut vc_ptrs: Vec<*const u32> = Vec::with_capacity(b);
                            for &sq in seqs {
                                let (kc, vc) = self.slot_kv_ptrs(sq, kv_idx);
                                k_ptrs.push(kc as *mut u32);
                                v_ptrs.push(vc as *mut u32);
                                kc_ptrs.push(kc as *const u32);
                                vc_ptrs.push(vc as *const u32);
                            }
                            unsafe {
                                ops_ext::rad_llm_qk_norm_rope_kv(
                                    s,
                                    self.q_buf.ptr as *mut f32,
                                    self.k_buf.ptr as *mut f32,
                                    self.v_buf.ptr as *const f32,
                                    qn_ptr,
                                    kn_ptr,
                                    kc0,
                                    vc0,
                                    self.d_pos.ptr as *const i32,
                                    self.d_kv_pos.ptr as *const i32,
                                    b as i32,
                                    self.cfg.n_head as i32,
                                    self.cfg.n_head_kv as i32,
                                    self.cfg.head_dim as i32,
                                    layer_rope_dim,
                                    self.max_ctx as i32,
                                    layer_theta,
                                    self.cfg.rms_eps,
                                    layer_neox,
                                    self.cfg.norm_weight_offset,
                                    0,
                                );
                                ops_ext::rad_llm_tq_store_kv_multi(
                                    s,
                                    self.k_buf.ptr as *const f32,
                                    self.v_buf.ptr as *const f32,
                                    k_ptrs.as_ptr(),
                                    v_ptrs.as_ptr(),
                                    self.d_kv_pos.ptr as *const i32,
                                    b as i32,
                                    self.cfg.n_head_kv as i32,
                                    self.cfg.head_dim as i32,
                                    self.kv_tq_bits,
                                );
                            }
                            if qsa_layer_ok && use_qsa_sparse {
                                let qsa = self.qsa.as_ref().unwrap();
                                let mut all_ok = true;
                                for (u, &sq) in seqs.iter().enumerate() {
                                    if let Some((kr, kp)) = self.slot_qsa_ptrs(sq, kv_idx) {
                                        if qsa.run_multi_slot_select(
                                            s, li, kr, kp, self.slot_max_ctx(sq), u,
                                            self.d_pos.ptr as *const i32, self.d_kv_pos.ptr as *const i32,
                                            layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset,
                                        ) && unsafe {
                                            qsa.run_sparse_tq(
                                                s,
                                                (self.q_buf.ptr as *const f32).add(u * q_stride),
                                                kc_ptrs[u],
                                                vc_ptrs[u],
                                                std::ptr::null(),
                                                (self.attn_out.ptr as *mut f32).add(u * q_stride),
                                                (self.d_kv_pos.ptr as *const i32).add(u),
                                                0,
                                                1,
                                                self.cfg.n_head as i32,
                                                self.cfg.n_head_kv as i32,
                                                self.cfg.head_dim as i32,
                                                self.cfg.attn_logit_softcap,
                                                self.kv_tq_bits,
                                                false,
                                            )
                                        } {
                                            continue;
                                        }
                                    }
                                    all_ok = false;
                                    break;
                                }
                                qsa_ran = all_ok;
                            } else if qsa_layer_ok {
                                let qsa = self.qsa.as_ref().unwrap();
                                let mut kr_ptrs: Vec<*mut u16> = Vec::with_capacity(b);
                                let mut kp_ptrs: Vec<*mut u16> = Vec::with_capacity(b);
                                let mut offs_i: Vec<i32> = Vec::with_capacity(b);
                                let mut lens_i: Vec<i32> = Vec::with_capacity(b);
                                let mut all_ptrs = true;
                                for (u, &sq) in seqs.iter().enumerate() {
                                    if let Some((kr, kp)) = self.slot_qsa_ptrs(sq, kv_idx) {
                                        kr_ptrs.push(kr);
                                        kp_ptrs.push(kp);
                                        offs_i.push(u as i32);
                                        lens_i.push(1);
                                    } else {
                                        all_ptrs = false;
                                        break;
                                    }
                                }
                                let mut caps_u: Vec<u64> = Vec::with_capacity(b);
                                for &sq in seqs {
                                    caps_u.push(self.slot_max_ctx(sq) as u64);
                                }
                                let all_same_ctx = seqs.iter().all(|&sq| self.slot_max_ctx(sq) == self.max_ctx);
                                let mut batched_qsa = all_ptrs && qsa.run_multi_prep_k_dev_caps(
                                    s, li, kr_ptrs.as_ptr(), kp_ptrs.as_ptr(), &offs_i, &lens_i, caps_u.as_ptr(),
                                    self.d_pos.ptr as *const i32, self.d_kv_pos.ptr as *const i32,
                                    b as i32, layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset,
                                );
                                if !batched_qsa && all_ptrs && all_same_ctx {
                                    batched_qsa = qsa.run_multi_prep_k_dev(
                                        s, li, kr_ptrs.as_ptr(), kp_ptrs.as_ptr(), &offs_i, &lens_i,
                                        self.d_pos.ptr as *const i32, self.d_kv_pos.ptr as *const i32,
                                        b as i32, layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset,
                                    );
                                }
                                if !batched_qsa {
                                    for (u, &sq) in seqs.iter().enumerate() {
                                        if let Some((kr, kp)) = self.slot_qsa_ptrs(sq, kv_idx) {
                                            let _ = qsa.run_multi_slot_prep_only(
                                                s, li, kr, kp, self.slot_max_ctx(sq), u,
                                                self.d_pos.ptr as *const i32, self.d_kv_pos.ptr as *const i32,
                                                layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset,
                                            );
                                        }
                                    }
                                }
                            }
                            if !qsa_ran {
                                unsafe {
                                    ops_ext::rad_llm_gqa_decode_tq_multi(
                                        s,
                                        self.q_buf.ptr as *const f32,
                                        kc_ptrs.as_ptr(),
                                        vc_ptrs.as_ptr(),
                                        self.attn_out.ptr as *mut f32,
                                        self.d_kv_pos.ptr as *const i32,
                                        b as i32,
                                        self.cfg.n_head as i32,
                                        self.cfg.n_head_kv as i32,
                                        self.cfg.head_dim as i32,
                                        layer_swa,
                                        self.cfg.attn_logit_softcap,
                                        self.kv_tq_bits,
                                    );
                                }
                            }
                        } else if self.kv_tq_bits == 0 && b <= 256 && matches!(self.cfg.head_dim, 64 | 128 | 256) {
                            let (kc0, vc0) = self.slot_kv_ptrs(seqs[0], kv_idx);
                            let mut k_ptrs: Vec<*mut u16> = Vec::with_capacity(b);
                            let mut v_ptrs: Vec<*mut u16> = Vec::with_capacity(b);
                            let mut kc_ptrs: Vec<*const u16> = Vec::with_capacity(b);
                            let mut vc_ptrs: Vec<*const u16> = Vec::with_capacity(b);
                            for &sq in seqs {
                                let (kc, vc) = self.slot_kv_ptrs(sq, kv_idx);
                                k_ptrs.push(kc);
                                v_ptrs.push(vc);
                                kc_ptrs.push(kc as *const u16);
                                vc_ptrs.push(vc as *const u16);
                            }
                            let swa_ring_active = is_swa && self.swa_ring_cap() > 0 && self.swa_ring_cap() < self.max_ctx;
                            let mut offs_ring = Vec::new();
                            let mut lens_ring = Vec::new();
                            let mut p0_ring = Vec::new();
                            if swa_ring_active {
                                offs_ring = (0..b as i32).collect();
                                lens_ring = vec![1i32; b];
                                let caps_ring: Vec<i32> = seqs.iter().map(|&sq| self.slot_max_ctx(sq) as i32).collect();
                                p0_ring = vec![0i32; b];
                                unsafe {
                                    ops_ext::rad_llm_qk_norm_rope_kv_multi(
                                        s,
                                        self.q_buf.ptr as *mut f32,
                                        self.k_buf.ptr as *mut f32,
                                        self.v_buf.ptr as *const f32,
                                        qn_ptr,
                                        kn_ptr,
                                        k_ptrs.as_ptr(),
                                        v_ptrs.as_ptr(),
                                        offs_ring.as_ptr(),
                                        lens_ring.as_ptr(),
                                        caps_ring.as_ptr(),
                                        self.d_pos.ptr as *const i32,
                                        self.d_kv_pos.ptr as *const i32,
                                        b as i32,
                                        1,
                                        self.cfg.n_head as i32,
                                        self.cfg.n_head_kv as i32,
                                        self.cfg.head_dim as i32,
                                        layer_rope_dim,
                                        layer_theta,
                                        self.cfg.rms_eps,
                                        layer_neox,
                                        self.cfg.norm_weight_offset,
                                        1,
                                    );
                                }
                            } else {
                                unsafe {
                                    ops_ext::rad_llm_qk_norm_rope_kv(
                                        s,
                                        self.q_buf.ptr as *mut f32,
                                        self.k_buf.ptr as *mut f32,
                                        self.v_buf.ptr as *const f32,
                                        qn_ptr,
                                        kn_ptr,
                                        kc0,
                                        vc0,
                                        self.d_pos.ptr as *const i32,
                                        self.d_kv_pos.ptr as *const i32,
                                        b as i32,
                                        self.cfg.n_head as i32,
                                        self.cfg.n_head_kv as i32,
                                        self.cfg.head_dim as i32,
                                        layer_rope_dim,
                                        self.max_ctx as i32,
                                        layer_theta,
                                        self.cfg.rms_eps,
                                        layer_neox,
                                        self.cfg.norm_weight_offset,
                                        0,
                                    );
                                    ops_ext::rad_llm_kv_store_f16_multi(
                                        s,
                                        self.k_buf.ptr as *const f32,
                                        self.v_buf.ptr as *const f32,
                                        k_ptrs.as_ptr(),
                                        v_ptrs.as_ptr(),
                                        self.d_kv_pos.ptr as *const i32,
                                        b as i32,
                                        self.cfg.n_head_kv as i32,
                                        self.cfg.head_dim as i32,
                                        self.max_ctx as i32,
                                    );
                                }
                            }
                            if qsa_layer_ok && use_qsa_sparse {
                                let qsa = self.qsa.as_ref().unwrap();
                                let mut all_ok = true;
                                for (u, &sq) in seqs.iter().enumerate() {
                                    if let Some((kr, kp)) = self.slot_qsa_ptrs(sq, kv_idx) {
                                        if qsa.run_multi_slot_select(
                                            s, li, kr, kp, self.slot_max_ctx(sq), u,
                                            self.d_pos.ptr as *const i32, self.d_kv_pos.ptr as *const i32,
                                            layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset,
                                        ) && unsafe {
                                            qsa.run_sparse_f16_ctx(
                                                s,
                                                (self.q_buf.ptr as *const f32).add(u * q_stride),
                                                kc_ptrs[u],
                                                vc_ptrs[u],
                                                std::ptr::null(),
                                                (self.attn_out.ptr as *mut f32).add(u * q_stride),
                                                (self.d_kv_pos.ptr as *const i32).add(u),
                                                0,
                                                1,
                                                self.cfg.n_head as i32,
                                                self.cfg.n_head_kv as i32,
                                                self.cfg.head_dim as i32,
                                                self.slot_max_ctx(sq),
                                                self.cfg.attn_logit_softcap,
                                                false,
                                            )
                                        } {
                                            continue;
                                        }
                                    }
                                    all_ok = false;
                                    break;
                                }
                                qsa_ran = all_ok;
                            } else if qsa_layer_ok {
                                let qsa = self.qsa.as_ref().unwrap();
                                let mut kr_ptrs: Vec<*mut u16> = Vec::with_capacity(b);
                                let mut kp_ptrs: Vec<*mut u16> = Vec::with_capacity(b);
                                let mut offs_i: Vec<i32> = Vec::with_capacity(b);
                                let mut lens_i: Vec<i32> = Vec::with_capacity(b);
                                let mut all_ptrs = true;
                                for (u, &sq) in seqs.iter().enumerate() {
                                    if let Some((kr, kp)) = self.slot_qsa_ptrs(sq, kv_idx) {
                                        kr_ptrs.push(kr);
                                        kp_ptrs.push(kp);
                                        offs_i.push(u as i32);
                                        lens_i.push(1);
                                    } else {
                                        all_ptrs = false;
                                        break;
                                    }
                                }
                                let mut caps_u: Vec<u64> = Vec::with_capacity(b);
                                for &sq in seqs {
                                    caps_u.push(self.slot_max_ctx(sq) as u64);
                                }
                                let all_same_ctx = seqs.iter().all(|&sq| self.slot_max_ctx(sq) == self.max_ctx);
                                let mut batched_qsa = all_ptrs && qsa.run_multi_prep_k_dev_caps(
                                    s, li, kr_ptrs.as_ptr(), kp_ptrs.as_ptr(), &offs_i, &lens_i, caps_u.as_ptr(),
                                    self.d_pos.ptr as *const i32, self.d_kv_pos.ptr as *const i32,
                                    b as i32, layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset,
                                );
                                if !batched_qsa && all_ptrs && all_same_ctx {
                                    batched_qsa = qsa.run_multi_prep_k_dev(
                                        s, li, kr_ptrs.as_ptr(), kp_ptrs.as_ptr(), &offs_i, &lens_i,
                                        self.d_pos.ptr as *const i32, self.d_kv_pos.ptr as *const i32,
                                        b as i32, layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset,
                                    );
                                }
                                if !batched_qsa {
                                    for (u, &sq) in seqs.iter().enumerate() {
                                        if let Some((kr, kp)) = self.slot_qsa_ptrs(sq, kv_idx) {
                                            let _ = qsa.run_multi_slot_prep_only(
                                                s, li, kr, kp, self.slot_max_ctx(sq), u,
                                                self.d_pos.ptr as *const i32, self.d_kv_pos.ptr as *const i32,
                                                layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset,
                                            );
                                        }
                                    }
                                }
                            }
                            if !qsa_ran {
                                unsafe {
                                    if swa_ring_active {
                                        ops_ext::rad_llm_gqa_tree_dpos_multi(
                                            s,
                                            self.q_buf.ptr as *const f32,
                                            kc_ptrs.as_ptr(),
                                            vc_ptrs.as_ptr(),
                                            offs_ring.as_ptr(),
                                            lens_ring.as_ptr(),
                                            p0_ring.as_ptr(),
                                            std::ptr::null(),
                                            self.attn_out.ptr as *mut f32,
                                            self.d_kv_pos.ptr as *const i32,
                                            b as i32,
                                            1,
                                            self.cfg.n_head as i32,
                                            self.cfg.n_head_kv as i32,
                                            self.cfg.head_dim as i32,
                                            layer_swa,
                                            self.cfg.attn_logit_softcap,
                                            1,
                                        );
                                    } else {
                                        ops_ext::rad_llm_gqa_decode_f16_multi(
                                            s,
                                            self.q_buf.ptr as *const f32,
                                            kc_ptrs.as_ptr(),
                                            vc_ptrs.as_ptr(),
                                            self.attn_out.ptr as *mut f32,
                                            self.d_kv_pos.ptr as *const i32,
                                            b as i32,
                                            self.cfg.n_head as i32,
                                            self.cfg.n_head_kv as i32,
                                            self.cfg.head_dim as i32,
                                            self.max_ctx as i32,
                                            layer_swa,
                                            self.cfg.attn_logit_softcap,
                                        );
                                    }
                                }
                            }
                        } else {
                            for (u, &sq) in seqs.iter().enumerate() {
                                let (kc, vc) = self.slot_kv_ptrs(sq, kv_idx);
                                let p_u = positions[u];
                                let slot_cap = self.slot_max_ctx(sq) as i32;
                                unsafe {
                                    let store_f16 = if self.kv_tq_bits > 0 { 0 } else { 1 };
                                    ops_ext::rad_llm_qk_norm_rope_kv(
                                        s,
                                        (self.q_buf.ptr as *mut f32).add(u * q_stride),
                                        (self.k_buf.ptr as *mut f32).add(u * kv_stride),
                                        (self.v_buf.ptr as *const f32).add(u * kv_stride),
                                        qn_ptr,
                                        kn_ptr,
                                        kc,
                                        vc,
                                        (self.d_pos.ptr as *const i32).add(u),
                                        (self.d_kv_pos.ptr as *const i32).add(u),
                                        1,
                                        self.cfg.n_head as i32,
                                        self.cfg.n_head_kv as i32,
                                        self.cfg.head_dim as i32,
                                        layer_rope_dim,
                                        slot_cap,
                                        layer_theta,
                                        self.cfg.rms_eps,
                                        layer_neox,
                                        self.cfg.norm_weight_offset,
                                        store_f16,
                                    );
                                    if self.kv_tq_bits > 0 {
                                        ops_ext::rad_llm_tq_store_kv(
                                            s,
                                            (self.k_buf.ptr as *const f32).add(u * kv_stride),
                                            (self.v_buf.ptr as *const f32).add(u * kv_stride),
                                            kc as *mut u32,
                                            vc as *mut u32,
                                            (self.d_kv_pos.ptr as *const i32).add(u),
                                            1,
                                            self.cfg.n_head_kv as i32,
                                            self.cfg.head_dim as i32,
                                            self.kv_tq_bits,
                                        );
                                        ops_ext::rad_llm_gqa_decode_tq(
                                            s,
                                            (self.q_buf.ptr as *const f32).add(u * q_stride),
                                            kc as *const u32,
                                            vc as *const u32,
                                            (self.attn_out.ptr as *mut f32).add(u * q_stride),
                                            p_u + 1,
                                            self.cfg.n_head as i32,
                                            self.cfg.n_head_kv as i32,
                                            self.cfg.head_dim as i32,
                                            layer_swa,
                                            self.cfg.attn_logit_softcap,
                                            self.kv_tq_bits,
                                        );
                                    } else {
                                        ops_ext::rad_llm_gqa_decode(
                                            s,
                                            (self.q_buf.ptr as *const f32).add(u * q_stride),
                                            kc as *const u16,
                                            vc as *const u16,
                                            (self.attn_out.ptr as *mut f32).add(u * q_stride),
                                            p_u + 1,
                                            self.cfg.n_head as i32,
                                            self.cfg.n_head_kv as i32,
                                            self.cfg.head_dim as i32,
                                            slot_cap,
                                            layer_swa,
                                            self.cfg.attn_logit_softcap,
                                        );
                                    }
                                }
                            }
                        }
                        mla_a.wo.matmul(s, self.attn_out.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                    }
                    StdAttn::Dsv41(_) => {
                        anyhow::bail!("Dsv41 attention requires single-sequence path");
                    }
                }
                if self.tp_world > 1 { self.maybe_tp_allreduce(s, self.proj_out.ptr as *mut f32, b * self.cfg.n_embd, (global_li * 2) as u32)?; }
                let pan_ptr = layer.post_attn_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                #[allow(unused_variables)]
                let ffn_rot_in = matches!(&layer.ffn, StdFfn::Dense(mlp) if mlp.rot_in);
                #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
                let mut ffn_rot_done = false;
                #[cfg(target_os = "macos")]
                if b <= 32 && ffn_rot_in && (n_embd & 1023) == 0 && n_embd <= 8192 {
                    if let Some(ref h) = self.hadamard {
                        if h.block_size == 1024 && !h.signs_after {
                            unsafe { ops_ext::rad_llm_post_res_rmsnorm_fwht(s, self.cur.ptr as *mut f32, self.proj_out.ptr as *const f32, pan_ptr, layer.ffn_norm.ptr as *const f32, h.signs_ptr(self.cfg.n_embd), self.norm_buf.ptr as *mut f32, self.rot_buf.ptr as *mut f32, n_embd, b as i32, self.cfg.rms_eps, self.cfg.norm_weight_offset, 0); }
                            ffn_rot_done = true;
                        }
                    }
                }
                let mut hc_ffn_q8_ready = false;
                if let Some(ref hc) = self.hc {
                    hc_ffn_q8_ready = hc.post_attn_pre_ffn(s, li, &self.proj_out, &self.norm_buf, self.xq_buf.ptr, b, self.cfg.rms_eps, self.cfg.norm_weight_offset, matches!(layer.ffn, StdFfn::MoeStacked(_)) || !ffn_rot_in)?;
                } else if !ffn_rot_done {
                    unsafe { ops_ext::rad_llm_post_res_rmsnorm_q8(s, self.cur.ptr as *mut f32, self.proj_out.ptr as *const f32, pan_ptr, layer.ffn_norm.ptr as *const f32, self.norm_buf.ptr as *mut f32, self.xq_buf.ptr, n_embd, b as i32, self.cfg.rms_eps, self.cfg.norm_weight_offset, self.post_norm_flag()); }
                }
                ffn_q8_ready = hc_ffn_q8_ready;
                ffn_rot_fused = ffn_rot_done;
            }

            let mut hc_post_ffn_done = false;
            match &self.layers[li].ffn {
                StdFfn::Dense(mlp) => {
                    let ffn_x_ptr = if ffn_rot_fused {
                        self.rot_buf.ptr as *const f32
                    } else if mlp.rot_in {
                        if let Some(ref h) = self.hadamard {
                            unsafe { ops_ext::rad_llm_fwht(s, self.norm_buf.ptr as *const f32, h.signs_ptr(self.cfg.n_embd), self.rot_buf.ptr as *mut f32, n_embd, b as i32, h.block_size as i32, h.fwd_mode(), 0, 0, 0); }
                            self.rot_buf.ptr as *const f32
                        } else {
                            self.norm_buf.ptr as *const f32
                        }
                    } else {
                        self.norm_buf.ptr as *const f32
                    };
                    if matches!(mlp.w_gate.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) {
                        unsafe { ops::rad_quantize_q8_1(s, ffn_x_ptr, self.xq_buf.ptr, n_embd, b as i32); }
                    }
                    Self::run_dense_mlp_on(
                        s,
                        mlp,
                        self.hadamard.as_ref(),
                        self.xq_buf.ptr,
                        ffn_x_ptr,
                        self.rot_buf.ptr as *mut f32,
                        self.gate_buf.ptr as *mut f32,
                        self.up_buf.ptr as *mut f32,
                        self.act_buf.ptr as *mut f32,
                        self.xq_buf.ptr,
                        self.proj_out.ptr as *mut f32,
                        b,
                        act_i,
                    )?;
                }
                StdFfn::Moe(moe) => {
                    let n_exp = moe.experts.len();
                    moe.router.matmul(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, self.router_logits.ptr as *mut f32, b)?;
                    unsafe {
                        ops::rad_zero_f32(s, self.moe_accum.ptr as *mut f32, (b * self.cfg.n_embd) as i32);
                        rad_hip::hipStreamSynchronize(s);
                    }
                    let mut h_logits = vec![0.0f32; b * n_exp];
                    let raw = unsafe { std::slice::from_raw_parts_mut(h_logits.as_mut_ptr() as *mut u8, h_logits.len() * 4) };
                    dev_copy_to_host(&self.router_logits, raw)?;
                    for t in 0..b {
                        let sel = self.route_topk(&h_logits[t * n_exp..(t + 1) * n_exp], moe.router_bias.as_deref());
                        let x_tok = unsafe { (self.norm_buf.ptr as *const f32).add(t * self.cfg.n_embd) };
                        let dst_tok = unsafe { (self.moe_accum.ptr as *mut f32).add(t * self.cfg.n_embd) };
                        for (ei, wt) in sel {
                            let exp = &moe.experts[ei];
                            unsafe { ops::rad_quantize_q8_1(s, x_tok, self.xq_buf.ptr, n_embd, 1); }
                            Self::run_dense_mlp_on(s, exp, self.hadamard.as_ref(), self.xq_buf.ptr, x_tok, self.rot_buf.ptr as *mut f32, self.gate_buf.ptr as *mut f32, self.up_buf.ptr as *mut f32, self.act_buf.ptr as *mut f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, 1, act_i)?;
                            unsafe { ops_ext::rad_llm_scale_add(s, dst_tok, self.proj_out.ptr as *const f32, wt, n_embd, 1); }
                        }
                    }
                    if let Some(ref sh) = moe.shared {
                        unsafe { ops::rad_quantize_q8_1(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, n_embd, b as i32); }
                        Self::run_dense_mlp_on(s, sh, self.hadamard.as_ref(), self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.rot_buf.ptr as *mut f32, self.gate_buf.ptr as *mut f32, self.up_buf.ptr as *mut f32, self.act_buf.ptr as *mut f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b, act_i)?;
                        if let Some(ref sg) = moe.shared_gate {
                            q4hc::apply_shared_expert_gate(s, &self.norm_buf, sg, &self.proj_out, self.cfg.n_embd, b)?;
                        }
                        unsafe { ops_ext::rad_llm_res_add_batch(s, self.moe_accum.ptr as *mut f32, self.proj_out.ptr as *const f32, n_embd, b as i32); }
                    }
                    unsafe {
                        rad_hip::hipMemcpyAsync(self.proj_out.ptr, self.moe_accum.ptr, b * self.cfg.n_embd * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                    }
                }
                StdFfn::MoeStacked(moe) => {
                    let sc = self.stacked_moe_scratch.as_ref().ok_or_else(|| anyhow::anyhow!("missing stacked moe scratch"))?;
                    let dst_routed = if moe.shared.is_some() { &self.moe_accum } else { &self.proj_out };
                    let defer_moe_red = b >= 2
                        && b <= 128
                        && moe.w_gate_s2.is_none()
                        && moe.exl3_i8_bits.is_none()
                        && moe.gguf_iq_types.is_none()
                        && moe.ssd_stream.is_none()
                        && moe.tt_moe_handle.is_none()
                        && moe.shared.is_some()
                        && moe.shared_gate.is_some()
                        && self.tp_world <= 1
                        && self.layers[li].post_ffn_norm.is_none()
                        && (self.cfg.n_embd & 3) == 0
                        && self.hc.as_ref().map_or(false, |h| h.hc_mult <= 4 && h.layers[li].ffn.fused_inject);
                    if defer_moe_red {
                        unsafe { ops_ext::rad_llm_moe_defer_reduce(self.moe_accum.ptr as *const f32, 1); }
                    }
                    let sh_done = if b <= 128 && moe.shared.is_some() {
                        q4hc::run_stacked_moe_routed_with_shared(s, moe, sc, &self.cfg, &self.norm_buf, &self.xq_buf, &self.router_logits, dst_routed, &self.act_buf, &self.proj_out, b, act_i, ffn_q8_ready, None)?
                    } else {
                        q4hc::run_stacked_moe_routed(s, moe, sc, &self.cfg, &self.norm_buf, &self.xq_buf, &self.router_logits, dst_routed, b, act_i, ffn_q8_ready)?;
                        false
                    };
                    if defer_moe_red {
                        unsafe { ops_ext::rad_llm_moe_defer_reduce(std::ptr::null(), 0); }
                    }
                    if let Some(ref sh) = moe.shared {
                        if !sh_done {
                            Self::run_dense_mlp_on(s, sh, self.hadamard.as_ref(), self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.rot_buf.ptr as *mut f32, self.gate_buf.ptr as *mut f32, self.up_buf.ptr as *mut f32, self.act_buf.ptr as *mut f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b, act_i)?;
                        }
                        if let (Some(ref sg), Some(ref hc)) = (&moe.shared_gate, &self.hc) {
                            if self.tp_world <= 1 && self.layers[li].post_ffn_norm.is_none() {
                                let can_fuse_next = li + 1 < self.layers.len() && self.ple.as_ref().map_or(true, |p| p.layer_slot_idx(global_li + 1).is_none());
                                let next_attn_needs_q8 = if li + 1 < self.layers.len() {
                                    match &self.layers[li + 1].attn {
                                        StdAttn::ShortConv(sc) => !sc.rot_in && matches!(sc.in_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0),
                                        StdAttn::Gqa(gqa) => !gqa.rot_in && (matches!(gqa.wq.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) || self.qsa.is_some()),
                                        StdAttn::Gdn(gdn) => !gdn.rot_in && matches!(gdn.wqkv.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0),
                                        StdAttn::Mla(_) => true,
                                        StdAttn::Dsv41(_) => false,
                                    }
                                } else { false };
                                let ring_ok = can_fuse_next && li + 1 < self.layers.len() && next_attn_needs_q8;
                                if ring_ok && hc.try_post_ffn_shared_moe_next_pre_attn_ring(s, li, &self.norm_buf, sg, &self.proj_out, &self.moe_accum, self.xq_buf.ptr, b, self.cfg.rms_eps, true, false) {
                                    hc_post_ffn_done = true;
                                    hc_next_pre_attn_done = true;
                                } else if can_fuse_next && hc.try_post_ffn_shared_moe_next_norm(s, li, &self.norm_buf, sg, &self.proj_out, &self.moe_accum, self.xq_buf.ptr, b, self.cfg.rms_eps) {
                                    hc_post_ffn_done = true;
                                    hc_next_norm_done = true;
                                } else if hc.try_post_ffn_shared_moe(s, li, &self.norm_buf, sg, &self.proj_out, &self.moe_accum, b) {
                                    hc_post_ffn_done = true;
                                }
                            }
                        }
                        if !hc_post_ffn_done {
                            if let Some(ref sg) = moe.shared_gate {
                                q4hc::apply_shared_expert_gate_dev(s, &self.norm_buf, sg, &self.proj_out, self.cfg.n_embd, b)?;
                            }
                            unsafe { ops_ext::rad_llm_res_add_batch(s, self.proj_out.ptr as *mut f32, self.moe_accum.ptr as *const f32, n_embd, b as i32); }
                        }
                    }
                }
            }

            if !hc_post_ffn_done && self.tp_world > 1 { self.maybe_tp_allreduce(s, self.proj_out.ptr as *mut f32, b * self.cfg.n_embd, (global_li * 2 + 1) as u32)?; }
            if let Some(ref hc) = self.hc {
                if !hc_post_ffn_done {
                    hc.post_sublayer(s, li, true, &self.proj_out, b)?;
                }
                has_pending_res = false;
                pending_post_ffn = std::ptr::null();
            } else if li + 1 < self.layers.len() {
                has_pending_res = true;
                pending_post_ffn = self.layers[li].post_ffn_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
            } else {
                if let Some(ref pfn) = self.layers[li].post_ffn_norm {
                    unsafe { ops_ext::rad_llm_rmsnorm(s, self.proj_out.ptr as *const f32, pfn.ptr as *const f32, self.proj_out.ptr as *mut f32, n_embd, b as i32, self.cfg.post_norm_eps, self.cfg.norm_weight_offset); }
                }
                unsafe { ops_ext::rad_llm_res_add_batch(s, self.cur.ptr as *mut f32, self.proj_out.ptr as *const f32, n_embd, b as i32); }
            }
        }

        if !self.has_lm_head { return Ok(false); }
        let skip_out_norm = self.hc.as_ref().map(|h| h.out_norm.is_some()).unwrap_or(false);
        let head_needs_q8 = match &self.lm_head {
            Some(head) => matches!(head.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0),
            None => self.tok_embd_fmt == 8 || self.tok_embd_fmt == 2,
        };
        let mut head_q8_ready = false;
        if let Some(ref hc) = self.hc {
            head_q8_ready = hc.collapse_to_out(s, &self.cur, self.xq_buf.ptr, b, self.cfg.rms_eps, self.cfg.norm_weight_offset, skip_out_norm && head_needs_q8 && !self.rot_lm_head)?;
        }
        let base_head_ptr = if skip_out_norm {
            self.cur.ptr as *const f32
        } else {
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, self.cur.ptr as *const f32, self.out_norm.ptr as *const f32, self.norm_buf.ptr as *mut f32, n_embd, b as i32, self.cfg.rms_eps, self.cfg.norm_weight_offset);
            }
            self.norm_buf.ptr as *const f32
        };
        let head_x_ptr = if self.rot_lm_head {
            if let Some(ref h) = self.hadamard {
                unsafe { ops_ext::rad_llm_fwht(s, base_head_ptr, h.signs_ptr(self.cfg.n_embd), self.rot_buf.ptr as *mut f32, n_embd, b as i32, h.block_size as i32, h.fwd_mode(), 0, 0, 0); }
                self.rot_buf.ptr as *const f32
            } else {
                base_head_ptr
            }
        } else {
            base_head_ptr
        };

        let mut screened_ok = false;
        if self.can_screen_lm_head(b) {
            if let Some(ref head) = self.lm_head {
                let xq_p = if cfg!(target_os = "macos") {
                    std::ptr::null()
                } else {
                    if !head_q8_ready {
                        unsafe { ops::rad_quantize_q8_1(s, head_x_ptr, self.xq_buf.ptr, n_embd, b as i32); }
                    }
                    self.xq_buf.ptr as *const core::ffi::c_void
                };
                let rc = unsafe {
                    ops_ext::rad_llm_lm_head_screen_sample(
                        s,
                        head.w.ptr as *const u8,
                        8,
                        xq_p,
                        head_x_ptr,
                        self.cfg.vocab_size as i32,
                        n_embd,
                        b as i32,
                        0,
                        0,
                        self.cfg.final_logit_softcap,
                        0.0,
                        if skip_rescore { -2 } else { 0 },
                        1.0,
                        0.0,
                        0,
                        args_ptr,
                        std::ptr::null_mut(),
                    )
                };
                if rc == 0 {
                    screened_ok = true;
                }
            }
        }
        if !screened_ok {
            if let Some(ref head) = self.lm_head {
                if head_q8_ready {
                    head.matmul_prequant(s, self.xq_buf.ptr, head_x_ptr, logits_ptr, b)?;
                } else {
                    head.matmul(s, head_x_ptr, self.xq_buf.ptr, logits_ptr, b)?;
                }
            } else {
                unsafe {
                    if self.tok_embd_fmt == 41 {
                        ops_ext::rad_llm_gemm_q1_0(s, self.tok_embd.ptr as *const u8, head_x_ptr, logits_ptr, self.cfg.vocab_size as i32, n_embd, b as i32);
                    } else if self.tok_embd_fmt == 42 {
                        ops_ext::rad_llm_gemm_q2_0(s, self.tok_embd.ptr as *const u8, head_x_ptr, logits_ptr, self.cfg.vocab_size as i32, n_embd, b as i32);
                    } else if self.tok_embd_fmt == 2 {
                        ops::rad_quantize_q8_1(s, head_x_ptr, self.xq_buf.ptr, n_embd, b as i32);
                        ops::rad_gemm_q4_0_sudot4(s, self.tok_embd.ptr as *const u8, self.xq_buf.ptr, logits_ptr, self.cfg.vocab_size as i32, n_embd, b as i32);
                    } else {
                        ops::rad_quantize_q8_1(s, head_x_ptr, self.xq_buf.ptr, n_embd, b as i32);
                        ops::rad_gemm_q8_0_sudot4(s, self.tok_embd.ptr as *const u8, self.xq_buf.ptr, logits_ptr, self.cfg.vocab_size as i32, n_embd, b as i32);
                    }
                }
            }
            unsafe {
                ops::rad_softcap_argmax_batch(s, logits_ptr, self.cfg.final_logit_softcap, self.cfg.vocab_size as i32, self.cfg.vocab_size as i32, args_ptr, b as i32);
            }
        }
        Ok(screened_ok)
    }
}
