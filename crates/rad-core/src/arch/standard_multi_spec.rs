use anyhow::Result;
use crate::arch::ops_ext;
use crate::arch::q4hc;
use crate::arch::standard::{StandardLlm, StdAttn, StdFfn};
use crate::ops;
use crate::ubtree::UBTreeDrafter;
use crate::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, LinearFormat};

pub(crate) struct Bf16SuppressGuard;

impl Bf16SuppressGuard {
    pub(crate) fn enter() -> Self {
        unsafe { ops_ext::rad_llm_bf16_suppress(1); }
        Self
    }
}

impl Drop for Bf16SuppressGuard {
    fn drop(&mut self) {
        unsafe { ops_ext::rad_llm_bf16_suppress(0); }
    }
}

fn tt_suffix_propose_1tok(hist: &[i32], anchor_tok: i32) -> i32 {
    let n = hist.len();
    if n == 0 {
        return anchor_tok;
    }
    let max_ctx = n.min(3);
    for ctx_len in (1..=max_ctx).rev() {
        let start = n.saturating_sub(ctx_len);
        let tail = &hist[start..n];
        let search_end = n.saturating_sub(1);
        if search_end <= ctx_len {
            continue;
        }
        for pos in (ctx_len..=search_end).rev() {
            if hist[pos] == anchor_tok && hist[pos - ctx_len..pos] == *tail && pos + 1 < n {
                return hist[pos + 1];
            }
        }
    }
    for pos in (0..n.saturating_sub(1)).rev() {
        if hist[pos] == anchor_tok {
            return hist[pos + 1];
        }
    }
    anchor_tok
}

impl StandardLlm {
    pub fn supports_multi_spec(&self) -> bool {
        if let Some(ref tt) = self.tt_qwen4 {
            return tt.is_finalized()
                && (tt.supports_batch_spec() || tt.supports_batch_pair())
                && std::env::var("RAD_TT_MULTI_SPEC").map(|v| v == "1").unwrap_or(false);
        }
        if let Some(tt) = self.tt_muse() {
            return tt.is_finalized()
                && tt.supports_batch_spec()
                && std::env::var("RAD_TT_MUSE_MULTI_SPEC").map(|v| v != "0").unwrap_or(true);
        }
        self.looped.is_none()
            && self.layers.iter().all(|l| {
                matches!(l.attn, StdAttn::Gqa(_) | StdAttn::Gdn(_))
                    && matches!(l.ffn, StdFfn::Dense(_) | StdFfn::MoeStacked(_))
            })
    }

    pub fn tt_supports_batch_spec(&self) -> bool {
        if let Some(ref tt) = self.tt_qwen4 {
            return tt.is_finalized() && tt.supports_batch_spec();
        }
        self.tt_muse()
            .map(|tt| tt.is_finalized() && tt.supports_batch_spec())
            .unwrap_or(false)
    }

    pub fn tt_supports_commit_and_draft_tree(&self) -> bool {
        if let Some(ref tt) = self.tt_qwen4 {
            return tt.is_finalized() && tt.supports_commit_and_draft_tree();
        }
        self.tt_muse()
            .map(|tt| tt.is_finalized() && tt.supports_commit_and_draft_tree())
            .unwrap_or(false)
    }

    pub fn tt_commit_and_draft_tree(
        &mut self,
        seq: usize,
        path: &[i32],
        anchor_tok: i32,
        tree_b: usize,
        max_total: usize,
    ) -> Result<Option<(Vec<i32>, Vec<i32>, Vec<i32>, Vec<u64>)>> {
        let n_acc = path.len();
        if n_acc == 0 {
            return Ok(None);
        }
        let commit_pos0 = self.tt_last_pos0;
        let draft_pos0 = commit_pos0 + n_acc;
        if let Some(tt) = self.tt_qwen4.clone() {
            let res = tt
                .commit_and_draft_tree(seq, path, commit_pos0, anchor_tok, draft_pos0, tree_b, max_total)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            if res.is_some() {
                let acc_toks: Vec<i32> = path
                    .iter()
                    .filter_map(|&n| self.tt_last_tree_tokens.get(n as usize).copied())
                    .collect();
                self.tt_advance_ple_prev(seq, &acc_toks);
                if seq == 0 {
                    self.pos = draft_pos0;
                } else if let Some(ref mut m) = self.multi {
                    if let Some(slot) = m.extra.get_mut(seq - 1) {
                        slot.pos = draft_pos0;
                    }
                }
            }
            return Ok(res);
        }
        if let Some(tt) = self.tt_muse() {
            let res = tt
                .commit_and_draft_tree(seq, path, commit_pos0, anchor_tok, draft_pos0, tree_b, max_total)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            if res.is_some() {
                if seq == 0 {
                    self.pos = draft_pos0;
                } else if let Some(ref mut m) = self.multi {
                    if let Some(slot) = m.extra.get_mut(seq - 1) {
                        slot.pos = draft_pos0;
                    }
                }
            }
            return Ok(res);
        }
        Ok(None)
    }

    pub fn tt_prefix_slot_count(&self) -> usize {
        self.tt_qwen4
            .as_ref()
            .map(|tt| tt.prefix_slot_count())
            .unwrap_or(0)
    }

    pub fn tt_prefix_save(&self, slot_id: usize, seq: usize, n_tok: usize) -> Result<()> {
        let Some(ref tt) = self.tt_qwen4 else {
            anyhow::bail!("tt_prefix_save requires tt_qwen4");
        };
        tt.prefix_save(slot_id, seq, n_tok)
            .map_err(|e| anyhow::anyhow!("{e}"))
    }

    pub fn tt_prefix_restore(&mut self, slot_id: usize, seq: usize, prefix_tokens: &[i32]) -> Result<usize> {
        let Some(tt) = self.tt_qwen4.clone() else {
            anyhow::bail!("tt_prefix_restore requires tt_qwen4");
        };
        let n_tok = tt
            .prefix_restore(slot_id, seq)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        if seq == 0 {
            self.pos = n_tok;
        } else if let Some(ref mut m) = self.multi {
            if let Some(slot) = m.extra.get_mut(seq - 1) {
                slot.pos = n_tok;
            }
        }
        self.tt_reset_ple_prev(seq);
        let tail_start = prefix_tokens.len().saturating_sub(16);
        let slice_end = n_tok.min(prefix_tokens.len());
        if tail_start < slice_end {
            self.tt_advance_ple_prev(seq, &prefix_tokens[tail_start..slice_end]);
        }
        Ok(n_tok)
    }

    pub fn tt_draft_multi_k(
        &self,
        seqs: &[usize],
        anchor_toks: &[i32],
        k_lens: &[usize],
        histories: Option<&[&[i32]]>,
    ) -> Result<Vec<Vec<i32>>> {
        let n = seqs.len();
        if n == 0 || n > 8 || anchor_toks.len() != n || k_lens.len() != n {
            anyhow::bail!("invalid tt_draft_multi_k args n={n}");
        }
        let max_k = k_lens.iter().copied().max().unwrap_or(1).clamp(1, 4);
        if let Some(ref tt) = self.tt_qwen4 {
            if tt.supports_dstreamer_draft_multi_k() {
                let seq_ids_i32: Vec<i32> = seqs.iter().map(|&sq| sq as i32).collect();
                let pos0s_i32: Vec<i32> = seqs.iter().map(|&sq| self.seq_pos(sq) as i32).collect();
                let k_i32: Vec<i32> = k_lens.iter().map(|&k| k.clamp(1, 4) as i32).collect();
                if let Some(chains) = tt
                    .dstreamer_draft_multi_k(&seq_ids_i32, anchor_toks, &pos0s_i32, &k_i32)
                    .map_err(|e| anyhow::anyhow!("{e}"))?
                {
                    if chains.len() == n {
                        return Ok(chains);
                    }
                }
            }
            if max_k <= 2 && tt.supports_dstreamer_draft_multi() {
                let drafts = self.tt_draft_multi_1step(seqs, anchor_toks, histories)?;
                let mut chains = Vec::with_capacity(n);
                for u in 0..n {
                    if k_lens[u] >= 2 {
                        chains.push(vec![anchor_toks[u], drafts[u]]);
                    } else {
                        chains.push(vec![anchor_toks[u]]);
                    }
                }
                return Ok(chains);
            }
        }
        if let Some(tt) = self.tt_muse() {
            if tt.supports_dstreamer_draft_multi_k() {
                let seq_ids_i32: Vec<i32> = seqs.iter().map(|&sq| sq as i32).collect();
                let pos0s_i32: Vec<i32> = seqs.iter().map(|&sq| self.seq_pos(sq) as i32).collect();
                let k_i32: Vec<i32> = k_lens.iter().map(|&k| k.clamp(1, 4) as i32).collect();
                if let Some(chains) = tt
                    .dstreamer_draft_multi_k(&seq_ids_i32, anchor_toks, &pos0s_i32, &k_i32)
                    .map_err(|e| anyhow::anyhow!("{e}"))?
                {
                    if chains.len() == n {
                        return Ok(chains);
                    }
                }
            }
            if max_k <= 2 && tt.supports_dstreamer_draft_multi() {
                let drafts = self.tt_draft_multi_1step(seqs, anchor_toks, histories)?;
                let mut chains = Vec::with_capacity(n);
                for u in 0..n {
                    if k_lens[u] >= 2 {
                        chains.push(vec![anchor_toks[u], drafts[u]]);
                    } else {
                        chains.push(vec![anchor_toks[u]]);
                    }
                }
                return Ok(chains);
            }
        }
        let mut chains = Vec::with_capacity(n);
        for u in 0..n {
            let ku = k_lens[u].clamp(1, 4);
            let mut ch = Vec::with_capacity(ku);
            ch.push(anchor_toks[u]);
            let mut prev = anchor_toks[u];
            for _ in 1..ku {
                let next = histories
                    .and_then(|hs| hs.get(u))
                    .map(|h| tt_suffix_propose_1tok(h, prev))
                    .unwrap_or(prev);
                ch.push(next);
                prev = next;
            }
            chains.push(ch);
        }
        Ok(chains)
    }

    pub fn tt_draft_multi_1step(
        &self,
        seqs: &[usize],
        anchor_toks: &[i32],
        histories: Option<&[&[i32]]>,
    ) -> Result<Vec<i32>> {
        let n = seqs.len();
        if n == 0 || n > 8 || anchor_toks.len() != n {
            anyhow::bail!("invalid tt_draft_multi_1step args n={n}");
        }
        if let Some(ref tt) = self.tt_qwen4 {
            if tt.supports_dstreamer_draft_multi() {
                let seq_ids_i32: Vec<i32> = seqs.iter().map(|&sq| sq as i32).collect();
                let pos0s_i32: Vec<i32> = seqs.iter().map(|&sq| self.seq_pos(sq) as i32).collect();
                if let Some(drafts) = tt
                    .dstreamer_draft_multi_1step(&seq_ids_i32, anchor_toks, &pos0s_i32)
                    .map_err(|e| anyhow::anyhow!("{e}"))?
                {
                    if drafts.len() == n {
                        return Ok(drafts);
                    }
                }
            }
        }
        if let Some(tt) = self.tt_muse() {
            if tt.supports_dstreamer_draft_multi() {
                let seq_ids_i32: Vec<i32> = seqs.iter().map(|&sq| sq as i32).collect();
                let pos0s_i32: Vec<i32> = seqs.iter().map(|&sq| self.seq_pos(sq) as i32).collect();
                if let Some(drafts) = tt
                    .dstreamer_draft_multi_1step(&seq_ids_i32, anchor_toks, &pos0s_i32)
                    .map_err(|e| anyhow::anyhow!("{e}"))?
                {
                    if drafts.len() == n {
                        return Ok(drafts);
                    }
                }
            }
        }
        let mut out = Vec::with_capacity(n);
        for u in 0..n {
            let proposed = histories
                .and_then(|hs| hs.get(u))
                .map(|h| tt_suffix_propose_1tok(h, anchor_toks[u]))
                .unwrap_or(anchor_toks[u]);
            out.push(proposed);
        }
        Ok(out)
    }

    pub fn tt_step_multi_pair_spec(
        &mut self,
        seqs: &[usize],
        anchor_toks: &[i32],
        draft_toks: &[i32],
    ) -> Result<(Vec<i32>, Vec<i32>, Vec<bool>)> {
        let n = seqs.len();
        if n == 0 || n > 8 || anchor_toks.len() != n || draft_toks.len() != n {
            anyhow::bail!("invalid tt_step_multi_pair_spec args n={n}");
        }
        let Some(tt) = self.tt_qwen4.clone() else {
            anyhow::bail!("tt_step_multi_pair_spec requires tt_qwen4");
        };
        let max_s = self.multi.as_ref().map(|m| m.max_seqs).unwrap_or(1);
        let mut seq_ids_i32 = Vec::with_capacity(n);
        let mut pos0s_i32 = Vec::with_capacity(n);
        let mut ple_batch = Vec::new();
        for u in 0..n {
            let sq = seqs[u];
            if sq >= max_s {
                anyhow::bail!("seq {sq} >= max_seqs {max_s}");
            }
            let p0 = self.seq_pos(sq);
            if p0 + 2 >= self.slot_max_ctx(sq) {
                anyhow::bail!("tt pair spec ctx overflow seq={sq}");
            }
            seq_ids_i32.push(sq as i32);
            pos0s_i32.push(p0 as i32);
            let pair = [anchor_toks[u], draft_toks[u]];
            let row_ple = self.tt_gather_ple_seq(sq, &pair);
            if !row_ple.is_empty() {
                ple_batch.extend_from_slice(&row_ple);
            }
        }
        let (a_preds, d_preds, accepted) = tt
            .step_decode_batch_pair(&seq_ids_i32, anchor_toks, draft_toks, &pos0s_i32, &ple_batch, true)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        for u in 0..n {
            let sq = seqs[u];
            let step = if accepted[u] { 2usize } else { 1usize };
            if sq == 0 {
                self.pos += step;
            } else if let Some(ref mut m) = self.multi {
                m.extra[sq - 1].pos += step;
            }
            if accepted[u] {
                self.tt_advance_ple_prev(sq, &[anchor_toks[u], draft_toks[u]]);
            } else {
                self.tt_advance_ple_prev(sq, &[anchor_toks[u]]);
            }
        }
        Ok((a_preds, d_preds, accepted))
    }

    pub fn prefill_seq_chunk_with_ubtree(
        &mut self,
        seq: usize,
        dr: &mut UBTreeDrafter,
        chunk_toks: &[i32],
        start_pos: usize,
        prompt_n: usize,
        is_last: bool,
    ) -> Result<Option<i32>> {
        if chunk_toks.is_empty() {
            anyhow::bail!("empty prefill chunk");
        }
        let saved_pending = self.take_gdn_pending_clearing_seq(seq);
        if seq != 0 {
            self.swap_slot_with_zero_raw(seq);
        }
        let target_layer_ids = dr.target_layer_ids.clone();
        let cap_layer_ids: Vec<usize> = target_layer_ids.iter().map(|&lid| lid + 1).collect();
        let n_cap = target_layer_ids.len();
        let n_embd = self.cfg.n_embd;
        let swa_tail = dr.swa_keep_tail();
        let chunk_len = chunk_toks.len();
        let (skip, keep) = match swa_tail {
            Some(w) => {
                let earliest = prompt_n.saturating_sub(w);
                if earliest >= start_pos + chunk_len {
                    (chunk_len, 0)
                } else {
                    let sk = earliest.saturating_sub(start_pos).min(chunk_len);
                    (sk, chunk_len - sk)
                }
            }
            None => (0, chunk_len),
        };
        let res = (|| -> Result<Option<i32>> {
            if start_pos == 0 {
                self.reset();
                dr.reset_seq(seq);
            }
            let pos_ids: Vec<i32> = (start_pos..start_pos + chunk_len).map(|i| i as i32).collect();
            if keep > 0 {
                if self.begin_prefill_dev_cap(&cap_layer_ids, skip, keep)? {
                    self.skip_last_layer_tail = if is_last { 1 } else { 2 };
                    let run_res = self.forward_chunk_ext(Some(chunk_toks), None, &pos_ids, start_pos, None, None, None);
                    let cap_ptr = self.end_prefill_dev_cap();
                    run_res?;
                    if skip > 0 {
                        dr.set_ctx_len_seq(seq, start_pos + skip);
                    }
                    dr.inject_context_dev_seq(seq, self.stream, cap_ptr, start_pos + skip, keep)?;
                } else {
                    let mut cap: Vec<(usize, Vec<f32>)> = cap_layer_ids
                        .iter()
                        .map(|&lid| (lid, Vec::new()))
                        .collect();
                    self.skip_last_layer_tail = if is_last { 1 } else { 2 };
                    self.forward_chunk_ext(Some(chunk_toks), None, &pos_ids, start_pos, None, Some(&mut cap), None)?;
                    if skip > 0 {
                        dr.set_ctx_len_seq(seq, start_pos + skip);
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
                    dr.inject_context_seq(seq, &concat_feats, start_pos + skip, keep)?;
                }
            } else {
                self.skip_last_layer_tail = if is_last { 1 } else { 2 };
                self.forward_chunk_ext(Some(chunk_toks), None, &pos_ids, start_pos, None, None, None)?;
                dr.set_ctx_len_seq(seq, start_pos + chunk_len);
            }
            self.pos = start_pos + chunk_len;
            if is_last {
                let tok = self.compute_last_logits_and_argmax(chunk_len - 1)?;
                Ok(Some(tok))
            } else {
                Ok(None)
            }
        })();
        if seq != 0 {
            self.swap_slot_with_zero_raw(seq);
        }
        self.restore_gdn_pending(saved_pending);
        res
    }

    pub fn has_ple(&self) -> bool {
        self.ple.is_some()
    }

    pub fn hip_stream(&self) -> rad_hip::HipStream {
        self.stream
    }

    pub fn draft_done_event(&mut self) -> Result<rad_hip::HipEvent> {
        self.ensure_tree_state(64)?;
        Ok(self.tree_state.as_ref().unwrap().draft_done_ev)
    }

    pub fn verify_multi_chains(
        &mut self,
        seqs: &[usize],
        chains: &[Vec<i32>],
        target_layer_ids: &[usize],
        sample_cfgs: &[Option<(f32, i32, f32, f32, u64)>],
    ) -> Result<Vec<Vec<i32>>> {
        let (_, preds) = self.verify_multi_chains_inner(seqs, Some(chains), None, target_layer_ids, sample_cfgs)?;
        Ok(preds)
    }

    pub fn verify_multi_chains_dev_toks(
        &mut self,
        seqs: &[usize],
        bs: usize,
        d_draft_toks: *const i32,
        done_ev: rad_hip::HipEvent,
        target_layer_ids: &[usize],
        sample_cfgs: &[Option<(f32, i32, f32, f32, u64)>],
    ) -> Result<(Vec<Vec<i32>>, Vec<Vec<i32>>)> {
        self.verify_multi_chains_inner(seqs, None, Some((d_draft_toks, bs, None, done_ev)), target_layer_ids, sample_cfgs)
    }

    pub fn verify_multi_chains_dev_toks_hetero(
        &mut self,
        seqs: &[usize],
        draft_bs: usize,
        user_lens: &[usize],
        d_draft_toks: *const i32,
        done_ev: rad_hip::HipEvent,
        target_layer_ids: &[usize],
        sample_cfgs: &[Option<(f32, i32, f32, f32, u64)>],
    ) -> Result<(Vec<Vec<i32>>, Vec<Vec<i32>>)> {
        self.verify_multi_chains_inner(seqs, None, Some((d_draft_toks, draft_bs, Some(user_lens), done_ev)), target_layer_ids, sample_cfgs)
    }

    fn verify_multi_chains_inner(
        &mut self,
        seqs: &[usize],
        chains_opt: Option<&[Vec<i32>]>,
        dev_toks_opt: Option<(*const i32, usize, Option<&[usize]>, rad_hip::HipEvent)>,
        target_layer_ids: &[usize],
        sample_cfgs: &[Option<(f32, i32, f32, f32, u64)>],
    ) -> Result<(Vec<Vec<i32>>, Vec<Vec<i32>>)> {
        let n_users = seqs.len();
        if n_users == 0 || n_users != sample_cfgs.len() {
            anyhow::bail!("invalid verify_multi_chains args");
        }
        for &sq in seqs {
            self.mark_slot_dirty(sq);
        }
        if let Some(chains) = chains_opt {
            if n_users != chains.len() {
                anyhow::bail!("invalid verify_multi_chains args");
            }
        }
        if !self.supports_multi_spec() {
            anyhow::bail!("model does not support multi spec");
        }
        if let Some(tt) = self.tt_qwen4.clone() {
            let Some(chains) = chains_opt else {
                anyhow::bail!("tt_qwen4 verify_multi_chains requires host chains");
            };
            if n_users > 8 {
                anyhow::bail!("tt_qwen4 verify_multi_chains n_users={n_users} > 8");
            }
            let max_s = self.multi.as_ref().map(|m| m.max_seqs).unwrap_or(1);
            let use_spec = tt.supports_batch_spec();
            if use_spec {
                let mut seq_ids_i32 = Vec::with_capacity(n_users);
                let mut pos0s_i32 = Vec::with_capacity(n_users);
                let mut k_lens_i32 = Vec::with_capacity(n_users);
                let mut tok_ids_flat = Vec::with_capacity(32);
                let mut ple_batch = Vec::new();
                for u in 0..n_users {
                    let sq = seqs[u];
                    if sq >= max_s {
                        anyhow::bail!("seq {sq} >= max_seqs {max_s}");
                    }
                    let ch = &chains[u];
                    if ch.is_empty() || ch.len() > 4 {
                        anyhow::bail!("tt_qwen4 verify_multi_chains requires chain len 1..=4, got {}", ch.len());
                    }
                    let p0 = self.seq_pos(sq);
                    if p0 + ch.len() >= self.slot_max_ctx(sq) {
                        anyhow::bail!("multi spec ctx overflow seq={sq}");
                    }
                    seq_ids_i32.push(sq as i32);
                    pos0s_i32.push(p0 as i32);
                    k_lens_i32.push(ch.len() as i32);
                    tok_ids_flat.extend_from_slice(ch);
                    let row_ple = self.tt_gather_ple_seq(sq, ch);
                    if !row_ple.is_empty() {
                        ple_batch.extend_from_slice(&row_ple);
                    }
                }
                let (preds_flat, _) = tt
                    .step_decode_batch_spec(&seq_ids_i32, &tok_ids_flat, &pos0s_i32, &k_lens_i32, &ple_batch, false)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                let mut preds = Vec::with_capacity(n_users);
                let mut off = 0usize;
                for u in 0..n_users {
                    let ku = chains[u].len();
                    preds.push(preds_flat[off..off + ku].to_vec());
                    off += ku;
                }
                return Ok((chains.to_vec(), preds));
            }
            let mut seq_ids_i32 = Vec::with_capacity(n_users);
            let mut anchor_toks = Vec::with_capacity(n_users);
            let mut draft_toks = Vec::with_capacity(n_users);
            let mut pos0s_i32 = Vec::with_capacity(n_users);
            let mut ple_batch = Vec::new();
            for u in 0..n_users {
                let sq = seqs[u];
                if sq >= max_s {
                    anyhow::bail!("seq {sq} >= max_seqs {max_s}");
                }
                let ch = &chains[u];
                if ch.is_empty() || ch.len() > 2 {
                    anyhow::bail!("tt_qwen4 verify_multi_chains requires chain len 1..=2, got {}", ch.len());
                }
                let p0 = self.seq_pos(sq);
                if p0 + ch.len() >= self.slot_max_ctx(sq) {
                    anyhow::bail!("multi spec ctx overflow seq={sq}");
                }
                let a_tok = ch[0];
                let d_tok = if ch.len() >= 2 { ch[1] } else { a_tok };
                seq_ids_i32.push(sq as i32);
                anchor_toks.push(a_tok);
                draft_toks.push(d_tok);
                pos0s_i32.push(p0 as i32);
                let row_ple = self.tt_gather_ple_seq(sq, &[a_tok, d_tok]);
                if !row_ple.is_empty() {
                    ple_batch.extend_from_slice(&row_ple);
                }
            }
            let (a_preds, d_preds, _) = tt
                .step_decode_batch_pair(&seq_ids_i32, &anchor_toks, &draft_toks, &pos0s_i32, &ple_batch, false)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let mut preds = Vec::with_capacity(n_users);
            for u in 0..n_users {
                if chains[u].len() >= 2 {
                    preds.push(vec![a_preds[u], d_preds[u]]);
                } else {
                    preds.push(vec![a_preds[u]]);
                }
            }
            return Ok((chains.to_vec(), preds));
        }
        if let Some(tt) = self.tt_muse() {
            let Some(chains) = chains_opt else {
                anyhow::bail!("tt_muse verify_multi_chains requires host chains");
            };
            if n_users > 8 {
                anyhow::bail!("tt_muse verify_multi_chains n_users={n_users} > 8");
            }
            let max_s = self.multi.as_ref().map(|m| m.max_seqs).unwrap_or(1);
            let mut seq_ids_i32 = Vec::with_capacity(n_users);
            let mut pos0s_i32 = Vec::with_capacity(n_users);
            let mut k_lens_i32 = Vec::with_capacity(n_users);
            let mut tok_ids_flat = Vec::with_capacity(32);
            for u in 0..n_users {
                let sq = seqs[u];
                if sq >= max_s {
                    anyhow::bail!("seq {sq} >= max_seqs {max_s}");
                }
                let ch = &chains[u];
                if ch.is_empty() || ch.len() > 4 {
                    anyhow::bail!("tt_muse verify_multi_chains requires chain len 1..=4, got {}", ch.len());
                }
                let p0 = self.seq_pos(sq);
                if p0 + ch.len() >= self.slot_max_ctx(sq) {
                    anyhow::bail!("multi spec ctx overflow seq={sq}");
                }
                seq_ids_i32.push(sq as i32);
                pos0s_i32.push(p0 as i32);
                k_lens_i32.push(ch.len() as i32);
                tok_ids_flat.extend_from_slice(ch);
            }
            let preds_flat = tt
                .step_decode_batch_spec(&seq_ids_i32, &tok_ids_flat, &pos0s_i32, &k_lens_i32)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let mut preds = Vec::with_capacity(n_users);
            let mut off = 0usize;
            for u in 0..n_users {
                let ku = chains[u].len();
                preds.push(preds_flat[off..off + ku].to_vec());
                off += ku;
            }
            return Ok((chains.to_vec(), preds));
        }
        let max_s = self.multi.as_ref().map(|m| m.max_seqs).unwrap_or(1);
        let mut offsets = Vec::with_capacity(n_users);
        let mut lengths = Vec::with_capacity(n_users);
        let mut pos0s = Vec::with_capacity(n_users);
        let mut toks_flat = Vec::new();
        let mut pos_flat = Vec::new();
        let mut gather_idx: Vec<i32> = Vec::new();
        let mut max_chain = 0usize;
        if let Some(chains) = chains_opt {
            for u in 0..n_users {
                let sq = seqs[u];
                if sq >= max_s {
                    anyhow::bail!("seq {sq} >= max_seqs {max_s}");
                }
                let ch = &chains[u];
                if ch.is_empty() || ch.len() > 64 {
                    anyhow::bail!("invalid chain len {}", ch.len());
                }
                offsets.push(toks_flat.len());
                lengths.push(ch.len());
                let p0 = self.seq_pos(sq);
                pos0s.push(p0);
                if p0 + ch.len() >= self.slot_max_ctx(sq) {
                    anyhow::bail!("multi spec ctx overflow seq={sq}");
                }
                max_chain = max_chain.max(ch.len());
                for (j, &tk) in ch.iter().enumerate() {
                    toks_flat.push(tk);
                    pos_flat.push((p0 + j) as i32);
                }
            }
        } else if let Some((_, bs, lens_opt, _)) = dev_toks_opt {
            if bs > 64 || (bs == 0 && lens_opt.is_none()) {
                anyhow::bail!("invalid dev_toks chain len {bs}");
            }
            if let Some(ulens) = lens_opt {
                if ulens.len() != n_users {
                    anyhow::bail!("invalid hetero lens len");
                }
                let tot_est: usize = ulens.iter().sum();
                pos_flat.reserve(tot_est);
                if bs > 0 {
                    gather_idx.reserve(tot_est);
                }
                for u in 0..n_users {
                    let sq = seqs[u];
                    if sq >= max_s {
                        anyhow::bail!("seq {sq} >= max_seqs {max_s}");
                    }
                    let ku = ulens[u];
                    if ku == 0 || (bs > 0 && ku > bs) || ku > 64 {
                        anyhow::bail!("invalid hetero chain len {ku} bs={bs}");
                    }
                    offsets.push(pos_flat.len());
                    lengths.push(ku);
                    let p0 = self.seq_pos(sq);
                    pos0s.push(p0);
                    if p0 + ku >= self.slot_max_ctx(sq) {
                        anyhow::bail!("multi spec ctx overflow seq={sq}");
                    }
                    max_chain = max_chain.max(ku);
                    for j in 0..ku {
                        pos_flat.push((p0 + j) as i32);
                        if bs > 0 {
                            gather_idx.push((u * bs + j) as i32);
                        }
                    }
                }
            } else {
                max_chain = bs;
                pos_flat.reserve(n_users * bs);
                for u in 0..n_users {
                    let sq = seqs[u];
                    if sq >= max_s {
                        anyhow::bail!("seq {sq} >= max_seqs {max_s}");
                    }
                    offsets.push(u * bs);
                    lengths.push(bs);
                    let p0 = self.seq_pos(sq);
                    pos0s.push(p0);
                    if p0 + bs >= self.slot_max_ctx(sq) {
                        anyhow::bail!("multi spec ctx overflow seq={sq}");
                    }
                    for j in 0..bs {
                        pos_flat.push((p0 + j) as i32);
                    }
                }
            }
        }
        let b = pos_flat.len();
        if b > self.max_batch {
            anyhow::bail!("verify_multi_chains b={b} > max_batch={}", self.max_batch);
        }
        self.ensure_tree_state(b.max(64))?;

        let owned_taps: Vec<usize> = if target_layer_ids.is_empty() && !self.anchor_tap_layers.is_empty() {
            self.anchor_tap_layers.clone()
        } else {
            Vec::new()
        };
        let target_layer_ids: &[usize] = if !owned_taps.is_empty() {
            &owned_taps
        } else {
            target_layer_ids
        };
        let n_embd = self.cfg.n_embd;
        let n_cap = target_layer_ids.len().max(1);
        let s = self.stream;

        let pb = unsafe { std::slice::from_raw_parts(pos_flat.as_ptr() as *const u8, b * 4) };
        if let Some((d_draft_toks, bs, lens_opt, done_ev)) = dev_toks_opt {
            unsafe {
                if !done_ev.is_null() {
                    let _ = rad_hip::hipStreamWaitEvent(s, done_ev, 0);
                }
                if lens_opt.is_some() && bs > 0 {
                    let rc = ops_ext::rad_llm_cap_gather_f32(
                        s,
                        d_draft_toks as *const f32,
                        self.d_toks.ptr as *mut f32,
                        gather_idx.as_ptr(),
                        (n_users * bs) as i32,
                        1,
                        -2,
                        b as i32,
                    );
                    if rc != 0 {
                        for u in 0..n_users {
                            rad_hip::hipMemcpyAsync(
                                (self.d_toks.ptr as *mut i32).add(offsets[u]) as *mut core::ffi::c_void,
                                d_draft_toks.add(u * bs) as *const core::ffi::c_void,
                                lengths[u] * 4,
                                rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                                s,
                            );
                        }
                    }
                } else if ops_ext::rad_llm_cap_gather_f32(s, d_draft_toks as *const f32, self.d_toks.ptr as *mut f32, std::ptr::null(), 1, b as i32, -1, 1) != 0 {
                    rad_hip::hipMemcpyAsync(self.d_toks.ptr, d_draft_toks as *const core::ffi::c_void, b * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                }
            }
        } else {
            let tb = unsafe { std::slice::from_raw_parts(toks_flat.as_ptr() as *const u8, b * 4) };
            dev_copy_from(&mut self.d_toks, tb, Some(s))?;
        }

        {
            let st = self.tree_state.as_mut().unwrap();
            let need_bytes = n_cap * b * n_embd * 4;
            let need_cap = st.d_cap_feats.as_ref().map(|buf| buf.len < need_bytes).unwrap_or(true) || st.cap_n_layers < n_cap;
            if need_cap {
                let cap_b_alloc = self.max_batch.min(2048).max(b).max(64);
                st.d_cap_feats = Some(dev_alloc(n_cap * cap_b_alloc * n_embd * 4)?);
                st.cap_n_layers = n_cap;
                st.verify_graphs.clear();
                st.verify_graph_warmed.clear();
                st.commit_graphs.clear();
                st.multi_verify_graphs.clear();
                st.multi_verify_warmed.clear();
            }
            st.cap_b = b;
            if st.chain_meta_len < max_chain {
                let meta_n = max_chain.max(16).min(st.max_nodes);
                let chain_parents: Vec<i32> = (0..meta_n).map(|i| i as i32 - 1).collect();
                let chain_anc: Vec<u64> = (0..meta_n).map(|i| if i == 63 { u64::MAX } else { (1u64 << (i + 1)) - 1 }).collect();
                let chain_path: Vec<i32> = (0..meta_n).map(|i| i as i32).collect();
                let parb = unsafe { std::slice::from_raw_parts(chain_parents.as_ptr() as *const u8, meta_n * 4) };
                let ancb = unsafe { std::slice::from_raw_parts(chain_anc.as_ptr() as *const u8, meta_n * 8) };
                let pathb = unsafe { std::slice::from_raw_parts(chain_path.as_ptr() as *const u8, meta_n * 4) };
                dev_copy_from(&mut st.d_parent, parb, Some(s))?;
                dev_copy_from(&mut st.d_anc, ancb, Some(s))?;
                dev_copy_from(&mut st.d_path, pathb, Some(s))?;
                st.chain_meta_len = meta_n;
            }
        }

        if let Some(ref mut ple) = self.ple {
            let chains = chains_opt.ok_or_else(|| anyhow::anyhow!("ple requires host chains"))?;
            if ple.ensure_tree_bufs(b)? {
                if let Some(st) = self.tree_state.as_mut() {
                    st.verify_graphs.clear();
                    st.verify_graph_warmed.clear();
                    st.commit_graphs.clear();
                    st.multi_verify_graphs.clear();
                    st.multi_verify_warmed.clear();
                }
            }
            for u in 0..n_users {
                let sq = seqs[u];
                if sq == 0 {
                    ple.fill_multi_chain_slot(offsets[u], &chains[u], None);
                } else if let Some(ref m) = self.multi {
                    ple.fill_multi_chain_slot(offsets[u], &chains[u], Some(&m.extra[sq - 1].ple_prev_tokens));
                }
            }
            ple.upload_multi_emb(s, b)?;
        }
        let lazy_env = std::env::var("RAD_MULTI_LAZY_GDN").ok();
        let can_lazy_gdn = n_users >= 1
            && n_users <= 256
            && lazy_env.as_deref() != Some("0")
            && self.layers.iter().all(|l| match &l.attn {
                StdAttn::Gdn(g) => g.head_dim == 128 && g.d_conv == 4,
                _ => true,
            });
        if can_lazy_gdn {
            let need_alt = self.tree_state.as_ref().map(|st| !st.gdn_saved.is_empty() && st.gdn_saved_alt.is_empty()).unwrap_or(false);
            if need_alt {
                let cap = self.tree_state.as_ref().unwrap().max_nodes;
                let mut alt = Vec::new();
                for (li, layer) in self.layers.iter().enumerate() {
                    if let StdAttn::Gdn(gdn) = &layer.attn {
                        let cdim = gdn.n_k_heads * gdn.head_dim * 2 + gdn.n_v_heads * gdn.head_dim;
                        alt.push(crate::arch::standard_tree::GdnTreeLayerSaved {
                            layer_idx: li,
                            qkv_raw: dev_alloc(cap * cdim * 4)?,
                            qkv_conv: dev_alloc(cap * cdim * 4)?,
                            alpha: dev_alloc(cap * gdn.n_v_heads * 4)?,
                            beta: dev_alloc(cap * gdn.n_v_heads * 4)?,
                        });
                    }
                }
                self.tree_state.as_mut().unwrap().gdn_saved_alt = alt;
            }
        }
        let pending_matches = self.tree_state.as_ref()
            .and_then(|st| st.gdn_pending.as_ref())
            .map(|p| can_lazy_gdn && p.path.is_none() && p.seqs.as_slice() == seqs)
            .unwrap_or(false);
        if !pending_matches {
            self.flush_pending_multi_gdn_commit();
        }
        let (cur_bank, use_roll, p_offs, p_accs) = {
            let st = self.tree_state.as_mut().unwrap();
            let mut p_offs = vec![0i32; n_users.max(16)];
            let mut p_accs = vec![0i32; n_users.max(16)];
            if let Some(p) = st.gdn_pending.take() {
                for u in 0..p.seqs.len().min(p_offs.len()) {
                    p_offs[u] = p.offsets[u] as i32;
                    p_accs[u] = p.acc_lens[u] as i32;
                }
            }
            let use_r = can_lazy_gdn && !st.gdn_saved_alt.is_empty();
            if use_r {
                (st.gdn_cur_bank, true, p_offs, p_accs)
            } else {
                st.gdn_cur_bank = 0;
                (0usize, false, p_offs, p_accs)
            }
        };
        let mut sparse_mask = 0u64;
        if let Some(ref qsa) = self.qsa {
            for u in 0..n_users.min(64) {
                if pos0s[u] + lengths[u] > qsa.top_k_blocks * qsa.kpool {
                    sparse_mask |= 1u64 << u;
                }
            }
        }
        let all_greedy = sample_cfgs.iter().all(|c| c.is_none());
        let screen_in_body = (all_greedy || (!cfg!(target_os = "macos") && b <= 64)) && b <= 4096 && self.can_screen_lm_head(1);
        let skip_rescore = screen_in_body && !all_greedy && !cfg!(target_os = "macos") && b <= 64;
        let bank_tag = (if use_roll { cur_bank + 1 } else { 0usize }) + if skip_rescore { 4 } else { 0 };
        let uniform_len = lengths.iter().all(|&l| l == lengths[0]);
        let has_gdn = self.layers.iter().any(|l| matches!(l.attn, StdAttn::Gdn(_)));
        let dev_ptrs_lvl = unsafe { ops_ext::rad_llm_multi_dev_ptrs_supported() };
        let use_dev_ol = !cfg!(target_os = "macos")
            && dev_ptrs_lvl >= 2
            && (!uniform_len || n_users >= 2)
            && sparse_mask == 0
            && (self.kv_tq_bits == 0 || self.cfg.head_dim == 256)
            && n_users >= 1
            && n_users <= 16
            && b <= 64
            && max_chain <= 16
            && self.cfg.head_dim <= 256
            && (!has_gdn || use_roll);
        let use_dev_ptrs = use_dev_ol
            || (!cfg!(target_os = "macos")
                && dev_ptrs_lvl > 0
                && uniform_len
                && sparse_mask == 0
                && (self.kv_tq_bits == 0 || (dev_ptrs_lvl >= 2 && self.cfg.head_dim == 256))
                && n_users >= 1
                && n_users <= 16
                && self.cfg.head_dim <= 256
                && (!has_gdn || use_roll));
        let cap_max_ku = if use_dev_ol {
            if max_chain <= 4 { 4 } else if max_chain <= 6 { 6 } else if max_chain <= 8 { 8 } else if max_chain <= 12 { 12 } else { 16 }
        } else {
            max_chain
        };
        let use_packed_m = use_dev_ol && b <= 64 && n_users <= 16;
        if use_packed_m {
            let mut meta = [0i32; 128];
            for i in 0..b {
                meta[i] = pos_flat[i];
            }
            for u in 0..n_users {
                meta[64 + u] = p_offs[u];
                meta[80 + u] = p_accs[u];
                meta[96 + u] = offsets[u] as i32;
                meta[112 + u] = lengths[u] as i32;
            }
            let st = self.tree_state.as_mut().unwrap();
            let used_pin_vm = if let Some(ref pin) = st.h_pin_multi {
                if pin.len >= 2048 + 128 * 4 {
                    unsafe {
                        let dst_h = (pin.ptr as *mut u8).add(2048);
                        std::ptr::copy_nonoverlapping(meta.as_ptr() as *const u8, dst_h, 128 * 4);
                        let rc = rad_hip::hipMemcpyAsync(st.d_verify_meta.ptr, dst_h as *const core::ffi::c_void, 128 * 4, rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, s);
                        rc == rad_hip::HIP_SUCCESS
                    }
                } else {
                    false
                }
            } else {
                false
            };
            if !used_pin_vm {
                let mb = unsafe { std::slice::from_raw_parts(meta.as_ptr() as *const u8, 128 * 4) };
                dev_copy_from(&mut st.d_verify_meta, mb, Some(s))?;
            }
        } else {
            dev_copy_from(&mut self.d_pos, pb, Some(s))?;
            unsafe {
                if ops_ext::rad_llm_cap_gather_f32(s, self.d_pos.ptr as *const f32, self.d_kv_pos.ptr as *mut f32, std::ptr::null(), 1, b as i32, -1, 1) != 0 {
                    rad_hip::hipMemcpyAsync(self.d_kv_pos.ptr, self.d_pos.ptr, b * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                }
            }
            let st = self.tree_state.as_mut().unwrap();
            if use_roll {
                let nb = p_offs.len() * 4;
                let ob = unsafe { std::slice::from_raw_parts(p_offs.as_ptr() as *const u8, nb) };
                let ab = unsafe { std::slice::from_raw_parts(p_accs.as_ptr() as *const u8, nb) };
                dev_copy_from(&mut st.d_prev_offs, ob, Some(s))?;
                dev_copy_from(&mut st.d_prev_accs, ab, Some(s))?;
            }
            if use_dev_ol {
                let co_i: Vec<i32> = offsets.iter().map(|&o| o as i32).collect();
                let cl_i: Vec<i32> = lengths.iter().map(|&l| l as i32).collect();
                let ob = unsafe { std::slice::from_raw_parts(co_i.as_ptr() as *const u8, n_users * 4) };
                let lb = unsafe { std::slice::from_raw_parts(cl_i.as_ptr() as *const u8, n_users * 4) };
                dev_copy_from(&mut st.d_cur_offs, ob, Some(s))?;
                dev_copy_from(&mut st.d_cur_lens, lb, Some(s))?;
            }
        }
        if use_dev_ptrs && self.tree_state.as_ref().map(|st| st.d_multi_ptrs_seqs.as_slice() != seqs).unwrap_or(true) {
            let n_layers = self.layers.len();
            let n_ple = self.ple.as_ref().map(|p| p.layers.len()).unwrap_or(0);
            let mut host_ptrs = vec![0u64; (n_layers * 64 + n_ple * 16 + 16).max(64)];
            for li in 0..n_layers {
                let base = li * 64;
                match &self.layers[li].attn {
                    StdAttn::Gdn(_) => {
                        for u in 0..n_users {
                            if let (Some(cp), Some(sp)) = (self.slot_conv_ptr(seqs[u], li), self.slot_gdn_ssm_ptr(seqs[u], li)) {
                                host_ptrs[base + u] = cp as u64;
                                host_ptrs[base + 16 + u] = sp as u64;
                            }
                        }
                    }
                    StdAttn::Gqa(_) => {
                        let kv_idx = if self.kv.len() == 1 { 0 } else { li };
                        for u in 0..n_users {
                            let (kc, vc) = self.slot_kv_ptrs(seqs[u], kv_idx);
                            host_ptrs[base + u] = kc as u64;
                            host_ptrs[base + 16 + u] = vc as u64;
                            if let Some((kr, kp)) = self.slot_qsa_ptrs(seqs[u], kv_idx) {
                                host_ptrs[base + 32 + u] = kr as u64;
                                host_ptrs[base + 48 + u] = kp as u64;
                            }
                        }
                    }
                    _ => {}
                }
            }
            if let Some(ref ple) = self.ple {
                for pidx in 0..n_ple {
                    let base = n_layers * 64 + pidx * 16;
                    for u in 0..n_users {
                        let sq = seqs[u];
                        let ptr = if sq == 0 {
                            ple.layers[pidx].conv_state.ptr as u64
                        } else {
                            self.multi.as_ref().unwrap().extra[sq - 1].ple_conv_states[pidx].ptr as u64
                        };
                        host_ptrs[base + u] = ptr;
                    }
                }
            }
            let caps_base = n_layers * 64 + n_ple * 16;
            for u in 0..n_users {
                host_ptrs[caps_base + u] = self.slot_max_ctx(seqs[u]) as u64;
            }
            let st = self.tree_state.as_mut().unwrap();
            let raw = unsafe { std::slice::from_raw_parts(host_ptrs.as_ptr() as *const u8, host_ptrs.len() * 8) };
            dev_copy_from(&mut st.d_multi_ptrs, raw, Some(s))?;
            st.d_multi_ptrs_seqs.clear(); st.d_multi_ptrs_seqs.extend_from_slice(seqs);
        }
        let is_contig = seqs.iter().enumerate().all(|(i, &sq)| sq == i);
        let is_c4_sub = (seqs.len() == 3 && seqs.last().copied().unwrap_or(99) < 4)
            || (seqs.len() == 2 && seqs.last().copied().unwrap_or(99) < 4);
        let is_c8_sub7 = seqs.len() == 7 && seqs.last().copied().unwrap_or(99) < 8;
        let can_graph = !cfg!(target_os = "macos")
            && self.tp_world <= 1
            && (uniform_len || use_dev_ol)
            && (use_dev_ptrs || is_contig || is_c4_sub || is_c8_sub7)
            && b <= 128
            && std::env::var("RAD_MULTI_GRAPH").map(|v| v != "0").unwrap_or(true)
            && std::env::var("RAD_STD_NO_GRAPH").map(|v| v != "1").unwrap_or(true);
        let mut ran_graph = false;
        let mut screened_ok = false;
        if can_graph {
            let same_ctx = seqs.iter().all(|&sq| self.slot_max_ctx(sq) == self.max_ctx);
            let graph_seqs: Vec<usize> = if use_dev_ptrs {
                if same_ctx || self.kv_tq_bits > 0 { vec![n_users] } else { vec![n_users, usize::from(seqs.first().copied() == Some(0))] }
            } else {
                seqs.to_vec()
            };
            let graph_lens: Vec<usize> = if use_dev_ol { vec![b, cap_max_ku] } else { lengths.clone() };
            let key5 = (graph_seqs.clone(), graph_lens.clone(), sparse_mask, screen_in_body, bank_tag);
            let have_graph = self.tree_state.as_ref().map(|st| {
                st.multi_verify_graphs.iter().any(|(gs, gl, gm, gsc, gbk, gids, _)| {
                    *gs == graph_seqs
                        && *gl == graph_lens
                        && *gm == sparse_mask
                        && *gsc == screen_in_body
                        && *gbk == bank_tag
                        && gids.as_slice() == target_layer_ids
                })
            }).unwrap_or(false);
            let failed = self.tree_state.as_ref().map(|st| st.multi_verify_failed.iter().any(|k| *k == key5)).unwrap_or(false);
            let warm_hits = self.tree_state.as_ref().map(|st| st.multi_verify_warmed.iter().filter(|k| **k == key5).count()).unwrap_or(0);
            let need_warm = if sparse_mask != 0 && n_users <= 3 { 32 } else if uniform_len || b <= 64 { 1 } else { 6 };
            if !have_graph && !failed {
                if warm_hits < need_warm {
                    self.tree_state.as_mut().unwrap().multi_verify_warmed.push(key5.clone());
                    screened_ok = self.enqueue_verify_multi_body(s, seqs, &offsets, &lengths, &pos0s, sparse_mask, target_layer_ids, true, screen_in_body, skip_rescore, cur_bank, use_roll, use_dev_ptrs, use_dev_ol, cap_max_ku)?;
                    ran_graph = true;
                } else {
                    unsafe { rad_hip::hipStreamSynchronize(s) };
                    let mut cap_ok = false;
                    let mut cap_screened = false;
                    let cap = unsafe {
                        rad_hip::CapturedGraph::capture(|gs| {
                            if let Ok(sc_ok) = self.enqueue_verify_multi_body(gs, seqs, &offsets, &lengths, &pos0s, sparse_mask, target_layer_ids, true, screen_in_body, skip_rescore, cur_bank, use_roll, use_dev_ptrs, use_dev_ol, cap_max_ku) {
                                cap_ok = true;
                                cap_screened = sc_ok;
                            }
                        })
                    };
                    let st = self.tree_state.as_mut().unwrap();
                    if cap_ok && (!screen_in_body || cap_screened) {
                        if let Ok(g) = cap {
                            if st.multi_verify_graphs.len() >= 512 {
                                st.multi_verify_graphs.remove(0);
                            }
                            st.multi_verify_graphs.push((graph_seqs.clone(), graph_lens.clone(), sparse_mask, screen_in_body, bank_tag, target_layer_ids.to_vec(), g));
                        } else {
                            st.multi_verify_failed.push(key5.clone());
                        }
                    } else {
                        st.multi_verify_failed.push(key5.clone());
                    }
                }
            }
            if !ran_graph {
                if let Some((_, _, _, gsc, _, _, ref g)) = self.tree_state.as_ref().unwrap().multi_verify_graphs.iter().find(|(gs, gl, gm, gsc, gbk, gids, _)| {
                    *gs == graph_seqs
                        && *gl == graph_lens
                        && *gm == sparse_mask
                        && *gsc == screen_in_body
                        && *gbk == bank_tag
                        && gids.as_slice() == target_layer_ids
                }) {
                    g.launch_on(s).map_err(rad_hip::HipFail)?;
                    ran_graph = true;
                    screened_ok = *gsc;
                }
            }
        }
        if !ran_graph {
            screened_ok = self.enqueue_verify_multi_body(s, seqs, &offsets, &lengths, &pos0s, sparse_mask, target_layer_ids, false, screen_in_body, skip_rescore, cur_bank, use_roll, use_dev_ptrs, use_dev_ol, cap_max_ku)?;
        }
        if !self.has_lm_head {
            unsafe { rad_hip::hipStreamSynchronize(s); }
            let empty_ch = lengths.iter().map(|&l| vec![0i32; l]).collect();
            let empty_pr = lengths.iter().map(|&l| vec![0i32; l]).collect();
            return Ok((empty_ch, empty_pr));
        }

        let st = self.tree_state.as_ref().unwrap();
        let d_out_ptr = st.d_out_toks.ptr as *mut i32;
        let vocab = self.cfg.vocab_size;
        if screened_ok && !all_greedy {
            if let (Some(ref head), Some(w_fmt)) = (&self.lm_head, self.lm_head_screen_fmt()) {
                let xq_p = self.xq_buf.ptr as *const core::ffi::c_void;
                let mut batched_ok = false;
                if b <= 256 {
                    let mut row_idxs = Vec::with_capacity(b);
                    let mut temps = Vec::with_capacity(b);
                    let mut top_ks = Vec::with_capacity(b);
                    let mut top_ps = Vec::with_capacity(b);
                    let mut min_ps = Vec::with_capacity(b);
                    let mut seeds = Vec::with_capacity(b);
                    for u in 0..n_users {
                        let off = offsets[u];
                        let ku = lengths[u];
                        if let Some((temp, top_k, top_p, min_p, seed)) = sample_cfgs[u] {
                            if temp > 1e-5 {
                                for j in 0..ku {
                                    row_idxs.push((off + j) as i32);
                                    temps.push(temp);
                                    top_ks.push(top_k);
                                    top_ps.push(top_p);
                                    min_ps.push(min_p);
                                    seeds.push(seed ^ ((j as u64).wrapping_mul(0x9e3779b97f4a7c15u64)));
                                }
                            } else if skip_rescore {
                                for j in 0..ku {
                                    row_idxs.push((off + j) as i32);
                                    temps.push(0.0);
                                    top_ks.push(0);
                                    top_ps.push(1.0);
                                    min_ps.push(0.0);
                                    seeds.push(0);
                                }
                            }
                        } else if skip_rescore {
                            for j in 0..ku {
                                row_idxs.push((off + j) as i32);
                                temps.push(0.0);
                                top_ks.push(0);
                                top_ps.push(1.0);
                                min_ps.push(0.0);
                                seeds.push(0);
                            }
                        }
                    }
                    if !row_idxs.is_empty() {
                        let rc = unsafe {
                            ops_ext::rad_llm_lm_head_screen_sample_multi(
                                s,
                                head.w.ptr as *const u8,
                                w_fmt,
                                xq_p,
                                vocab as i32,
                                n_embd as i32,
                                self.cfg.final_logit_softcap,
                                row_idxs.as_ptr(),
                                temps.as_ptr(),
                                top_ks.as_ptr(),
                                top_ps.as_ptr(),
                                min_ps.as_ptr(),
                                seeds.as_ptr(),
                                row_idxs.len() as i32,
                                d_out_ptr,
                            )
                        };
                        batched_ok = rc == 0;
                    } else {
                        batched_ok = true;
                    }
                }
                if !batched_ok {
                    for u in 0..n_users {
                        let off = offsets[u];
                        let ku = lengths[u];
                        let (temp, top_k, top_p, min_p, seed) = match sample_cfgs[u] {
                            Some(c) if c.0 > 1e-5 => c,
                            _ if skip_rescore => (0.0, 0, 1.0, 0.0, 0),
                            _ => continue,
                        };
                        let rc = unsafe {
                            ops_ext::rad_llm_lm_head_screen_sample(
                                s,
                                head.w.ptr as *const u8,
                                w_fmt,
                                xq_p,
                                std::ptr::null(),
                                vocab as i32,
                                n_embd as i32,
                                ku as i32,
                                -1,
                                off as i32,
                                self.cfg.final_logit_softcap,
                                temp,
                                top_k,
                                top_p,
                                min_p,
                                seed,
                                d_out_ptr.add(off),
                                std::ptr::null_mut(),
                            )
                        };
                        if rc != 0 {
                            screened_ok = false;
                            break;
                        }
                    }
                }
            } else {
                screened_ok = false;
            }
        }
        if !screened_ok {
            let head_x_ptr = self.verify_head_x_ptr();
            let mut multi_screened = false;
            if self.can_screen_lm_head(1) {
                let skip_out_norm = self.hc.as_ref().map(|h| h.out_norm.is_some()).unwrap_or(false);
                let head_q8_ready = !cfg!(target_os = "macos")
                    && skip_out_norm
                    && !self.rot_lm_head
                    && self.lm_head.as_ref().map(|h| matches!(h.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)).unwrap_or(false);
                multi_screened = self.try_screen_verify_multi_users(s, head_x_ptr, head_q8_ready, &offsets, &lengths, sample_cfgs, b, d_out_ptr);
            }
            if !multi_screened {
                let logits_ptr = st.d_tree_logits.ptr as *mut f32;
                if let Some(ref head) = self.lm_head {
                    head.matmul(s, head_x_ptr, self.xq_buf.ptr, logits_ptr, b)?;
                } else {
                    unsafe {
                        ops::rad_quantize_q8_1(s, head_x_ptr, self.xq_buf.ptr, n_embd as i32, b as i32);
                        ops::rad_gemm_q8_0_sudot4(s, self.tok_embd.ptr as *const u8, self.xq_buf.ptr, logits_ptr, vocab as i32, n_embd as i32, b as i32);
                    }
                }
                if all_greedy {
                    unsafe {
                        ops::rad_softcap_argmax_batch(s, logits_ptr, self.cfg.final_logit_softcap, vocab as i32, vocab as i32, d_out_ptr, b as i32);
                    }
                } else {
                    for u in 0..n_users {
                        let off = offsets[u];
                        let ku = lengths[u];
                        unsafe {
                            if let Some((temp, top_k, top_p, min_p, seed)) = sample_cfgs[u] {
                                if temp > 1e-5 {
                                    ops_ext::rad_llm_sample_topk_topp(s, (logits_ptr as *const f32).add(off * vocab), d_out_ptr.add(off), vocab as i32, ku as i32, temp, top_k, top_p, min_p, seed);
                                } else {
                                    ops::rad_softcap_argmax_batch(s, logits_ptr.add(off * vocab), self.cfg.final_logit_softcap, vocab as i32, vocab as i32, d_out_ptr.add(off), ku as i32);
                                }
                            } else {
                                ops::rad_softcap_argmax_batch(s, logits_ptr.add(off * vocab), self.cfg.final_logit_softcap, vocab as i32, vocab as i32, d_out_ptr.add(off), ku as i32);
                            }
                        }
                    }
                }
            }
        }
        let mut preds_flat = vec![0i32; b];
        let mut draft_flat = if dev_toks_opt.is_some() { vec![0i32; b] } else { Vec::new() };
        let st_ref = self.tree_state.as_ref().unwrap();
        let used_pin = if let Some(ref pin) = st_ref.h_pin_multi {
            if pin.len >= b * 8 {
                unsafe {
                    let p0 = pin.ptr as *mut i32;
                    let p1 = p0.add(b);
                    rad_hip::hipMemcpyAsync(p0 as *mut core::ffi::c_void, st_ref.d_out_toks.ptr, b * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST, s);
                    if dev_toks_opt.is_some() {
                        rad_hip::hipMemcpyAsync(p1 as *mut core::ffi::c_void, self.d_toks.ptr as *const core::ffi::c_void, b * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST, s);
                    }
                    rad_hip::hipStreamSynchronize(s);
                    std::ptr::copy_nonoverlapping(p0, preds_flat.as_mut_ptr(), b);
                    if dev_toks_opt.is_some() {
                        std::ptr::copy_nonoverlapping(p1, draft_flat.as_mut_ptr(), b);
                    }
                }
                true
            } else {
                false
            }
        } else {
            false
        };
        if !used_pin {
            unsafe { rad_hip::hipStreamSynchronize(s); }
            let raw_p = unsafe { std::slice::from_raw_parts_mut(preds_flat.as_mut_ptr() as *mut u8, b * 4) };
            dev_copy_to_host(&st_ref.d_out_toks, raw_p)?;
            if dev_toks_opt.is_some() {
                unsafe {
                    rad_hip::hipMemcpy(draft_flat.as_mut_ptr() as *mut core::ffi::c_void, self.d_toks.ptr as *const core::ffi::c_void, b * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST);
                }
            }
        }
        let mut out_preds = Vec::with_capacity(n_users);
        let mut out_chains = Vec::with_capacity(if dev_toks_opt.is_some() { n_users } else { 0 });
        for u in 0..n_users {
            out_preds.push(preds_flat[offsets[u]..offsets[u] + lengths[u]].to_vec());
            if dev_toks_opt.is_some() {
                out_chains.push(draft_flat[offsets[u]..offsets[u] + lengths[u]].to_vec());
            }
        }
        Ok((out_chains, out_preds))
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_verify_multi_body(
        &self,
        s: rad_hip::HipStream,
        seqs: &[usize],
        offsets: &[usize],
        lengths: &[usize],
        pos0s: &[usize],
        sparse_mask: u64,
        target_layer_ids: &[usize],
        use_dpos: bool,
        screen_in_body: bool,
        skip_rescore: bool,
        cur_bank: usize,
        use_roll: bool,
        use_dev_ptrs: bool,
        use_dev_ol: bool,
        cap_max_ku: usize,
    ) -> Result<bool> {
        let n_users = seqs.len();
        let b: usize = lengths.iter().sum();
        let _bf16_guard = if b >= 128 { Some(Bf16SuppressGuard::enter()) } else { None };
        let n_embd = self.cfg.n_embd;
        let n_embd_i = n_embd as i32;
        let st_meta = self.tree_state.as_ref().unwrap();
        let d_parent_ptr = st_meta.d_parent.ptr as *const i32;
        let d_anc_ptr = st_meta.d_anc.ptr as *const u64;
        let d_cap_ptr = st_meta.d_cap_feats.as_ref().unwrap().ptr as *mut f32;
        let d_mp_base = st_meta.d_multi_ptrs.ptr as *const u64;
        let (d_pos_p, d_kv_pos_p, d_po_p, d_pa_p, d_co_p, d_cl_p) = if use_dev_ol && b <= 64 && n_users <= 16 {
            let vm = st_meta.d_verify_meta.ptr as *const i32;
            unsafe { (vm, vm, vm.add(64), vm.add(80), vm.add(96), vm.add(112)) }
        } else {
            (
                self.d_pos.ptr as *const i32,
                self.d_kv_pos.ptr as *const i32,
                st_meta.d_prev_offs.ptr as *const i32,
                st_meta.d_prev_accs.ptr as *const i32,
                st_meta.d_cur_offs.ptr as *const i32,
                st_meta.d_cur_lens.ptr as *const i32,
            )
        };
        let tree_ssm_ptr = st_meta
            .tree_ssm
            .as_ref()
            .map(|x| x.ptr as *mut f32)
            .unwrap_or(std::ptr::null_mut());

        self.embed_tokens_into_dev_on(s, self.d_toks.ptr as *const i32, self.cur.ptr as *mut f32, b)?;
        unsafe {
            if self.inv_embd {
                if let Some(ref h) = self.hadamard {
                    ops_ext::rad_llm_fwht(s, self.cur.ptr as *const f32, h.signs_ptr(n_embd), self.cur.ptr as *mut f32, n_embd_i, b as i32, h.block_size as i32, h.inv_mode(), 0, 0, 0);
                }
            }
        }
        if let Some(ref hc) = self.hc {
            hc.init_from_embd(s, &self.cur, b)?;
        }

        let neox = if self.cfg.rope_neox { 1 } else { 0 };
        let act_i = self.cfg.act_kind as i32;
        let q_stride = self.cfg.n_head * self.cfg.head_dim;
        let kv_stride = self.cfg.n_head_kv * self.cfg.head_dim;
        let use_block_input_tap = self.use_hc_block_input_tap();
        let mut has_pending_res = false;
        let mut pending_post_ffn: *const f32 = std::ptr::null();
        let mut hc_next_norm_done = false;
        let any_qsa_sparse = sparse_mask != 0;

        for li in 0..self.layers.len() {
            let global_li = self.layer_offset + li;
            if let (Some(ref hc), Some(ref ple)) = (&self.hc, &self.ple) {
                if let Some(pidx) = ple.layer_slot_idx(global_li) {
                    let mut conv_ptrs: Vec<*mut f32> = Vec::with_capacity(n_users);
                    for &sq in seqs {
                        let ptr = if sq == 0 {
                            ple.layers[pidx].conv_state.ptr as *mut f32
                        } else {
                            self.multi.as_ref().unwrap().extra[sq - 1].ple_conv_states[pidx].ptr as *mut f32
                        };
                        conv_ptrs.push(ptr);
                    }
                    let d_conv = if use_dev_ptrs {
                        Some(unsafe { d_mp_base.add(self.layers.len() * 64 + pidx * 16) as *const *const f32 })
                    } else {
                        None
                    };
                    let d_ol = if use_dev_ol {
                        Some((d_co_p, d_cl_p, cap_max_ku))
                    } else {
                        None
                    };
                    ple.apply_multi_chains_dev_ol(s, global_li, &hc.streams, self.xq_buf.ptr, &conv_ptrs, d_conv, d_ol, &offsets, &lengths, d_parent_ptr, b, self.cfg.rms_eps)?;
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

            let layer = &self.layers[li];
            let attn_rot_in = match &layer.attn {
                StdAttn::Gqa(gqa) => gqa.rot_in,
                StdAttn::Gdn(gdn) => gdn.rot_in,
                _ => false,
            };
            let attn_needs_q8 = match &layer.attn {
                StdAttn::Gqa(gqa) => matches!(gqa.wq.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) || self.qsa.is_some(),
                StdAttn::Gdn(gdn) => matches!(gdn.wqkv.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0),
                _ => true,
            };
            let delta_ptr = if has_pending_res { self.proj_out.ptr as *const f32 } else { std::ptr::null() };
            let post_ptr = if has_pending_res { pending_post_ffn } else { std::ptr::null() };
            let mut hc_attn_q8_ready = false;
            if let Some(ref hc) = self.hc {
                if hc_next_norm_done {
                    hc_attn_q8_ready = hc.pre_sublayer_from_normed(s, li, false, &self.norm_buf, self.xq_buf.ptr, b, attn_needs_q8 && !attn_rot_in)?;
                    hc_next_norm_done = false;
                } else {
                    hc_attn_q8_ready = hc.pre_sublayer(s, li, false, &self.norm_buf, self.xq_buf.ptr, b, self.cfg.rms_eps, self.cfg.norm_weight_offset, attn_needs_q8 && !attn_rot_in)?;
                }
                if use_block_input_tap {
                    if let Some(ci) = target_layer_ids.iter().position(|&lid| lid + 1 == li) {
                        unsafe {
                            let dst = d_cap_ptr.add(ci * b * n_embd);
                            if ops_ext::rad_llm_cap_gather_f32(s, self.norm_buf.ptr as *const f32, dst, std::ptr::null(), 1, n_embd_i, -1, b as i32) != 0 {
                                rad_hip::hipMemcpyAsync(dst as *mut core::ffi::c_void, self.norm_buf.ptr, b * n_embd * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                            }
                        }
                    }
                }
            } else {
                unsafe {
                    ops_ext::rad_llm_post_res_rmsnorm_q8(s, self.cur.ptr as *mut f32, delta_ptr, post_ptr, layer.attn_norm.ptr as *const f32, self.norm_buf.ptr as *mut f32, self.xq_buf.ptr, n_embd_i, b as i32, self.cfg.rms_eps, self.cfg.norm_weight_offset, self.post_norm_flag());
                }
            }
            let attn_x_ptr = if attn_rot_in {
                if let Some(ref h) = self.hadamard {
                    unsafe { ops_ext::rad_llm_fwht(s, self.norm_buf.ptr as *const f32, h.signs_ptr(n_embd), self.rot_buf.ptr as *mut f32, n_embd_i, b as i32, h.block_size as i32, h.fwd_mode(), 0, 0, 0); }
                    self.rot_buf.ptr as *const f32
                } else {
                    self.norm_buf.ptr as *const f32
                }
            } else {
                self.norm_buf.ptr as *const f32
            };
            if attn_needs_q8 && !hc_attn_q8_ready {
                unsafe { ops::rad_quantize_q8_1(s, attn_x_ptr, self.xq_buf.ptr, n_embd_i, b as i32); }
            }
            has_pending_res = false;
            pending_post_ffn = std::ptr::null();

            match &layer.attn {
                StdAttn::Gdn(gdn) => {
                    let st_ref = self.tree_state.as_ref().ok_or_else(|| anyhow::anyhow!("missing tree_state"))?;
                    let cur_vec = if cur_bank == 1 && !st_ref.gdn_saved_alt.is_empty() { &st_ref.gdn_saved_alt } else { &st_ref.gdn_saved };
                    let gs_cur = cur_vec.iter().find(|x| x.layer_idx == li).ok_or_else(|| anyhow::anyhow!("missing gdn_saved"))?;
                    let (qkv_raw_ptr, qkv_conv_ptr, alpha_ptr, beta_ptr) = (
                        gs_cur.qkv_raw.ptr as *mut f32,
                        gs_cur.qkv_conv.ptr as *mut f32,
                        gs_cur.alpha.ptr as *mut f32,
                        gs_cur.beta.ptr as *mut f32,
                    );
                    let max_pair_b = 64;
                    let mut gdn_pair_done = false;
                    if b >= 1 && b <= max_pair_b && matches!(gdn.wqkv.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && gdn.wqkv.fmt == gdn.wgate.fmt && gdn.wqkv.bias.is_none() && gdn.wgate.bias.is_none() {
                        let k_arg = if gdn.wqkv.fmt == LinearFormat::Q8_0 { -(gdn.wqkv.n_in as i32) } else { gdn.wqkv.n_in as i32 };
                        gdn_pair_done = unsafe { ops_ext::rad_llm_pair_q4_b14(s, gdn.wqkv.w.ptr as *const u8, gdn.wgate.w.ptr as *const u8, self.xq_buf.ptr, qkv_raw_ptr, self.gdn_z_buf.ptr as *mut f32, gdn.wqkv.n_out as i32, gdn.wgate.n_out as i32, k_arg, b as i32) == 0 };
                    }
                    if !gdn_pair_done {
                        gdn.wqkv.matmul_prequant(s, self.xq_buf.ptr, attn_x_ptr, qkv_raw_ptr, b)?;
                        gdn.wgate.matmul_prequant(s, self.xq_buf.ptr, attn_x_ptr, self.gdn_z_buf.ptr as *mut f32, b)?;
                    }
                    let max_ab_b = if cfg!(target_os = "macos") { 1024 } else { 128 };
                    let mut ab_done = false;
                    if b >= 2 && b <= max_ab_b && gdn.walpha.fmt == LinearFormat::F32 && gdn.wbeta.fmt == LinearFormat::F32 && gdn.walpha.bias.is_none() && gdn.wbeta.bias.is_none() {
                        ab_done = unsafe {
                            ops_ext::rad_llm_gemv_f16_pair_b4(s, gdn.walpha.w.ptr as *const f32, gdn.wbeta.w.ptr as *const f32, self.norm_buf.ptr as *const f32, alpha_ptr, beta_ptr, gdn.walpha.n_out as i32, gdn.wbeta.n_out as i32, gdn.walpha.n_in as i32, b as i32) == 0
                        };
                    }
                    if !ab_done {
                        gdn.walpha.matmul(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, alpha_ptr, b)?;
                        gdn.wbeta.matmul(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, beta_ptr, b)?;
                    }
                    let conv_dim = gdn.n_k_heads * gdn.head_dim * 2 + gdn.n_v_heads * gdn.head_dim;
                    let v_dim = gdn.n_v_heads * gdn.head_dim;
                    let nk_arg = if gdn.v_grouped { -(gdn.n_k_heads as i32) } else { gdn.n_k_heads as i32 };
                    let gdn_eps = if self.cfg.arch_name.contains("qwen4") { -self.cfg.rms_eps } else { self.cfg.rms_eps };
                    let mut gdn_batched = false;
                    let mut gdn_wo_q8_ready = false;
                    let want_gdn_q8 = !cfg!(target_os = "macos") && !gdn.rot_o && gdn.head_dim == 128 && matches!(gdn.wo.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
                    if n_users >= 1 && n_users <= 256 && gdn.head_dim == 128 && gdn.d_conv == 4 {
                        let mut c_ptrs = vec![std::ptr::null_mut::<f32>(); n_users];
                        let mut s_ptrs = vec![std::ptr::null_mut::<f32>(); n_users];
                        let mut offs_i = vec![0i32; n_users];
                        let mut lens_i = vec![0i32; n_users];
                        let mut ok_p = true;
                        for u in 0..n_users {
                            match (self.slot_conv_ptr(seqs[u], li), self.slot_gdn_ssm_ptr(seqs[u], li)) {
                                (Some(cp), Some(sp)) => {
                                    c_ptrs[u] = cp;
                                    s_ptrs[u] = sp;
                                    offs_i[u] = offsets[u] as i32;
                                    lens_i[u] = lengths[u] as i32;
                                }
                                _ => { ok_p = false; break; }
                            }
                        }
                        if ok_p {
                            if use_roll && !st_ref.gdn_saved_alt.is_empty() {
                                let prev_vec = if cur_bank == 1 { &st_ref.gdn_saved } else { &st_ref.gdn_saved_alt };
                                if let Some(gs_prev) = prev_vec.iter().find(|x| x.layer_idx == li) {
                                    let (c_arg, s_arg, offs_arg, lens_arg, nu_arg) = if use_dev_ol {
                                        unsafe {
                                            (
                                                d_mp_base.add(li * 64) as *const *mut f32,
                                                d_mp_base.add(li * 64 + 16) as *const *mut f32,
                                                d_co_p,
                                                d_cl_p,
                                                -(1000 + n_users as i32),
                                            )
                                        }
                                    } else if use_dev_ptrs {
                                        unsafe {
                                            (
                                                d_mp_base.add(li * 64) as *const *mut f32,
                                                d_mp_base.add(li * 64 + 16) as *const *mut f32,
                                                offs_i.as_ptr(),
                                                lens_i.as_ptr(),
                                                -(n_users as i32),
                                            )
                                        }
                                    } else {
                                        (c_ptrs.as_ptr(), s_ptrs.as_ptr(), offs_i.as_ptr(), lens_i.as_ptr(), n_users as i32)
                                    };
                                    if want_gdn_q8 {
                                        gdn_batched = unsafe {
                                            ops_ext::rad_llm_gdn_recur_chain_multi_roll(
                                                s,
                                                gs_prev.qkv_raw.ptr as *const f32,
                                                gs_prev.qkv_conv.ptr as *const f32,
                                                gs_prev.alpha.ptr as *const f32,
                                                gs_prev.beta.ptr as *const f32,
                                                d_po_p,
                                                d_pa_p,
                                                qkv_raw_ptr as *const f32, gdn.conv_w.ptr as *const f32, qkv_conv_ptr,
                                                self.gdn_z_buf.ptr as *const f32, alpha_ptr as *const f32, beta_ptr as *const f32,
                                                gdn.ssm_a.ptr as *const f32, gdn.ssm_dt.ptr as *const f32, gdn.ssm_norm.ptr as *const f32,
                                                c_arg, s_arg, offs_arg, lens_arg,
                                                self.xq_buf.ptr as *mut f32, conv_dim as i32, gdn.d_conv as i32,
                                                nk_arg, gdn.n_v_heads as i32, -(gdn.head_dim as i32), nu_arg, gdn_eps,
                                            ) == 0
                                        };
                                        if gdn_batched {
                                            gdn_wo_q8_ready = true;
                                        }
                                    }
                                    if !gdn_batched {
                                        gdn_batched = unsafe {
                                            ops_ext::rad_llm_gdn_recur_chain_multi_roll(
                                                s,
                                                gs_prev.qkv_raw.ptr as *const f32,
                                                gs_prev.qkv_conv.ptr as *const f32,
                                                gs_prev.alpha.ptr as *const f32,
                                                gs_prev.beta.ptr as *const f32,
                                                d_po_p,
                                                d_pa_p,
                                                qkv_raw_ptr as *const f32, gdn.conv_w.ptr as *const f32, qkv_conv_ptr,
                                                self.gdn_z_buf.ptr as *const f32, alpha_ptr as *const f32, beta_ptr as *const f32,
                                                gdn.ssm_a.ptr as *const f32, gdn.ssm_dt.ptr as *const f32, gdn.ssm_norm.ptr as *const f32,
                                                c_arg, s_arg, offs_arg, lens_arg,
                                                self.attn_out.ptr as *mut f32, conv_dim as i32, gdn.d_conv as i32,
                                                nk_arg, gdn.n_v_heads as i32, gdn.head_dim as i32, nu_arg, gdn_eps,
                                            ) == 0
                                        };
                                    }
                                }
                            }
                            if !gdn_batched {
                                gdn_batched = unsafe {
                                    ops_ext::rad_llm_gdn_recur_chain_multi(
                                        s, qkv_raw_ptr as *const f32, gdn.conv_w.ptr as *const f32, qkv_conv_ptr,
                                        self.gdn_z_buf.ptr as *const f32, alpha_ptr as *const f32, beta_ptr as *const f32,
                                        gdn.ssm_a.ptr as *const f32, gdn.ssm_dt.ptr as *const f32, gdn.ssm_norm.ptr as *const f32,
                                        c_ptrs.as_ptr(), s_ptrs.as_ptr(), offs_i.as_ptr(), lens_i.as_ptr(),
                                        self.attn_out.ptr as *mut f32, conv_dim as i32, gdn.d_conv as i32,
                                        nk_arg, gdn.n_v_heads as i32, gdn.head_dim as i32, n_users as i32, gdn_eps,
                                    ) == 0
                                };
                            }
                        }
                    }
                    if !gdn_batched {
                        for u in 0..n_users {
                            let off = offsets[u];
                            let ku = lengths[u];
                            let c_st = self.slot_conv_ptr(seqs[u], li).ok_or_else(|| anyhow::anyhow!("missing gdn conv"))?;
                            let s_st = self.slot_gdn_ssm_ptr(seqs[u], li).ok_or_else(|| anyhow::anyhow!("missing gdn ssm"))?;
                            unsafe {
                                ops_ext::rad_llm_gdn_conv_silu_tree(
                                    s,
                                    (qkv_raw_ptr as *const f32).add(off * conv_dim),
                                    gdn.conv_w.ptr as *const f32,
                                    c_st as *const f32,
                                    d_parent_ptr,
                                    qkv_conv_ptr.add(off * conv_dim),
                                    conv_dim as i32,
                                    gdn.d_conv as i32,
                                    ku as i32,
                                );
                                ops_ext::rad_llm_gdn_recur_tree(
                                    s,
                                    (qkv_conv_ptr as *const f32).add(off * conv_dim),
                                    (self.gdn_z_buf.ptr as *const f32).add(off * v_dim),
                                    (alpha_ptr as *const f32).add(off * gdn.n_v_heads),
                                    (beta_ptr as *const f32).add(off * gdn.n_v_heads),
                                    gdn.ssm_a.ptr as *const f32,
                                    gdn.ssm_dt.ptr as *const f32,
                                    gdn.ssm_norm.ptr as *const f32,
                                    s_st as *const f32,
                                    tree_ssm_ptr,
                                    d_parent_ptr,
                                    (self.attn_out.ptr as *mut f32).add(off * v_dim),
                                    nk_arg,
                                    gdn.n_v_heads as i32,
                                    gdn.head_dim as i32,
                                    ku as i32,
                                    gdn_eps,
                                );
                            }
                        }
                    }
                    if gdn_wo_q8_ready {
                        gdn.wo.matmul_prequant(s, self.xq_buf.ptr, self.attn_out.ptr as *const f32, self.proj_out.ptr as *mut f32, b)?;
                    } else {
                        let wo_in = if gdn.rot_o {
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
                }
                StdAttn::Gqa(gqa) => {
                    let qsa_layer_ok = layer_swa == 0 && self.qsa.as_ref().map(|q| q.has_layer(li, kv_idx)).unwrap_or(false);
                    let q_proj_dst = if gqa.q_has_gate { self.q_full_buf.ptr as *mut f32 } else { self.q_buf.ptr as *mut f32 };
                    let max_qkv_b = 64;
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
                    } else if let Some(ref ag) = gqa.attn_gate {
                        ag.matmul_prequant(s, self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.head_gate_buf.ptr as *mut f32, b)?;
                    }
                    let qn_ptr = layer.q_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                    let kn_ptr = layer.k_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                    if qsa_layer_ok {
                        self.qsa.as_ref().unwrap().run_multi_proj(s, li, self.xq_buf.ptr, attn_x_ptr, b, any_qsa_sparse)?;
                    }
                    let use_tq = self.kv_tq_bits > 0;
                    let mut qk_batched = false;
                    let mut gqa_batched = false;
                    let mut qsa_batched = false;
                    let mut tq_store_batched = false;
                    if n_users >= 1 && n_users <= 256 && self.cfg.head_dim <= 256 {
                        let mut kc_ptrs = vec![std::ptr::null_mut::<u16>(); n_users];
                        let mut vc_ptrs = vec![std::ptr::null_mut::<u16>(); n_users];
                        let mut kr_ptrs = vec![std::ptr::null_mut::<u16>(); n_users];
                        let mut kp_ptrs = vec![std::ptr::null_mut::<u16>(); n_users];
                        let mut offs_i = vec![0i32; n_users];
                        let mut lens_i = vec![0i32; n_users];
                        let mut caps_i = vec![0i32; n_users];
                        let mut p0_i = vec![0i32; n_users];
                        let mut max_ku = 0i32;
                        let mut qsa_ptrs_ok = qsa_layer_ok;
                        for u in 0..n_users {
                            let (kc, vc) = self.slot_kv_ptrs(seqs[u], kv_idx);
                            kc_ptrs[u] = kc;
                            vc_ptrs[u] = vc;
                            if qsa_ptrs_ok {
                                if let Some((kr, kp)) = self.slot_qsa_ptrs(seqs[u], kv_idx) {
                                    kr_ptrs[u] = kr;
                                    kp_ptrs[u] = kp;
                                } else {
                                    qsa_ptrs_ok = false;
                                }
                            }
                            offs_i[u] = offsets[u] as i32;
                            lens_i[u] = lengths[u] as i32;
                            caps_i[u] = self.slot_max_ctx(seqs[u]) as i32;
                            p0_i[u] = pos0s[u] as i32;
                            if lens_i[u] > max_ku { max_ku = lens_i[u]; }
                        }
                        let (kc_arg, vc_arg, offs_arg, lens_arg, nu_arg, max_ku_arg) = if use_dev_ol {
                            unsafe {
                                (
                                    d_mp_base.add(li * 64) as *const *mut u16,
                                    d_mp_base.add(li * 64 + 16) as *const *mut u16,
                                    d_co_p,
                                    d_cl_p,
                                    -(1000 + n_users as i32),
                                    cap_max_ku as i32,
                                )
                            }
                        } else if use_dev_ptrs {
                            unsafe {
                                (
                                    d_mp_base.add(li * 64) as *const *mut u16,
                                    d_mp_base.add(li * 64 + 16) as *const *mut u16,
                                    offs_i.as_ptr(),
                                    lens_i.as_ptr(),
                                    -(n_users as i32),
                                    max_ku,
                                )
                            }
                        } else {
                            (kc_ptrs.as_ptr(), vc_ptrs.as_ptr(), offs_i.as_ptr(), lens_i.as_ptr(), n_users as i32, max_ku)
                        };
                        qk_batched = unsafe {
                            ops_ext::rad_llm_qk_norm_rope_kv_multi(
                                s, self.q_buf.ptr as *mut f32, self.k_buf.ptr as *mut f32, self.v_buf.ptr as *const f32,
                                qn_ptr, kn_ptr, kc_arg, vc_arg,
                                offs_arg, lens_arg, caps_i.as_ptr(),
                                d_pos_p, d_kv_pos_p,
                                nu_arg, max_ku_arg, self.cfg.n_head as i32, self.cfg.n_head_kv as i32,
                                self.cfg.head_dim as i32, layer_rope_dim, layer_theta, self.cfg.rms_eps,
                                layer_neox, self.cfg.norm_weight_offset, if use_tq { 0 } else { 1 },
                            ) == 0
                        };
                        if qsa_ptrs_ok && sparse_mask == 0 {
                            let caps_u64: Vec<u64> = caps_i.iter().map(|&c| c as u64).collect();
                            let n_ple = self.ple.as_ref().map(|p| p.layers.len()).unwrap_or(0);
                            let caps_base = self.layers.len() * 64 + n_ple * 16;
                            let (kr_arg, kp_arg, cap_arg) = if use_dev_ptrs {
                                unsafe {
                                    (
                                        d_mp_base.add(li * 64 + 32) as *const *mut u16,
                                        d_mp_base.add(li * 64 + 48) as *const *mut u16,
                                        d_mp_base.add(caps_base),
                                    )
                                }
                            } else {
                                (kr_ptrs.as_ptr(), kp_ptrs.as_ptr(), caps_u64.as_ptr())
                            };
                            qsa_batched = self.qsa.as_ref().unwrap().run_multi_prep_k_dev_caps_raw(
                                s, li, kr_arg, kp_arg, offs_arg, lens_arg, cap_arg,
                                d_pos_p, d_kv_pos_p,
                                nu_arg, layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset,
                            );
                            if !qsa_batched && seqs.iter().all(|&sq| self.slot_max_ctx(sq) == self.max_ctx) {
                                qsa_batched = self.qsa.as_ref().unwrap().run_multi_prep_k_dev_raw(
                                    s, li, kr_arg, kp_arg, offs_arg, lens_arg,
                                    d_pos_p, d_kv_pos_p,
                                    nu_arg, layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset,
                                );
                            }
                        }
                        if qk_batched && use_tq {
                            tq_store_batched = unsafe {
                                ops_ext::rad_llm_tq_store_kv_multi_dev(
                                    s, self.k_buf.ptr as *const f32, self.v_buf.ptr as *const f32,
                                    kc_arg as *const *mut u32, vc_arg as *const *mut u32,
                                    offs_arg, lens_arg, d_kv_pos_p,
                                    nu_arg, max_ku_arg, self.cfg.n_head_kv as i32,
                                    self.cfg.head_dim as i32, self.kv_tq_bits,
                                ) == 0
                            };
                        }
                        if qk_batched && !use_tq && sparse_mask == 0 {
                            gqa_batched = unsafe {
                                ops_ext::rad_llm_gqa_tree_dpos_multi(
                                    s, self.q_buf.ptr as *const f32,
                                    kc_arg as *const *const u16, vc_arg as *const *const u16,
                                    offs_arg, lens_arg, p0_i.as_ptr(),
                                    d_anc_ptr, self.attn_out.ptr as *mut f32, d_kv_pos_p,
                                    nu_arg, max_ku_arg, self.cfg.n_head as i32, self.cfg.n_head_kv as i32,
                                    self.cfg.head_dim as i32, layer_swa, self.cfg.attn_logit_softcap,
                                    if use_dpos { 1 } else { 0 },
                                ) == 0
                            };
                        } else if qk_batched && use_tq && tq_store_batched && sparse_mask == 0 {
                            gqa_batched = unsafe {
                                ops_ext::rad_llm_gqa_batch_tq_dpos_multi(
                                    s, self.q_buf.ptr as *const f32,
                                    kc_arg as *const *const u32, vc_arg as *const *const u32,
                                    offs_arg, lens_arg, p0_i.as_ptr(),
                                    d_anc_ptr, self.attn_out.ptr as *mut f32, d_kv_pos_p,
                                    nu_arg, max_ku_arg, self.cfg.n_head as i32, self.cfg.n_head_kv as i32,
                                    self.cfg.head_dim as i32, layer_swa, self.cfg.attn_logit_softcap,
                                    self.kv_tq_bits, if use_dpos { 1 } else { 0 },
                                ) == 0
                            };
                        }
                    }
                    if !qk_batched || !gqa_batched || (qsa_layer_ok && !qsa_batched) || (use_tq && !tq_store_batched) {
                    for u in 0..n_users {
                        let off = offsets[u];
                        let ku = lengths[u];
                        let pos0_u = pos0s[u];
                        let d_p0_u = if use_dpos { unsafe { d_kv_pos_p.add(off) } } else { std::ptr::null() };
                        let (kc, vc) = self.slot_kv_ptrs(seqs[u], kv_idx);
                        let slot_cap = self.slot_max_ctx(seqs[u]);
                        unsafe {
                            if !qk_batched {
                                ops_ext::rad_llm_qk_norm_rope_kv(
                                    s,
                                    (self.q_buf.ptr as *mut f32).add(off * q_stride),
                                    (self.k_buf.ptr as *mut f32).add(off * kv_stride),
                                    (self.v_buf.ptr as *const f32).add(off * kv_stride),
                                    qn_ptr,
                                    kn_ptr,
                                    kc,
                                    vc,
                                    d_pos_p.add(off),
                                    d_kv_pos_p.add(off),
                                    ku as i32,
                                    self.cfg.n_head as i32,
                                    self.cfg.n_head_kv as i32,
                                    self.cfg.head_dim as i32,
                                    layer_rope_dim,
                                    slot_cap as i32,
                                    layer_theta,
                                    self.cfg.rms_eps,
                                    layer_neox,
                                    self.cfg.norm_weight_offset,
                                    if use_tq { 0 } else { 1 },
                                );
                            }
                            if use_tq && !tq_store_batched {
                                ops_ext::rad_llm_tq_store_kv(
                                    s,
                                    (self.k_buf.ptr as *const f32).add(off * kv_stride),
                                    (self.v_buf.ptr as *const f32).add(off * kv_stride),
                                    kc as *mut u32,
                                    vc as *mut u32,
                                    d_kv_pos_p.add(off),
                                    ku as i32,
                                    self.cfg.n_head_kv as i32,
                                    self.cfg.head_dim as i32,
                                    self.kv_tq_bits,
                                );
                            }
                        }
                        let mut qsa_ran = false;
                        if qsa_layer_ok && !qsa_batched {
                            let qsa = self.qsa.as_ref().unwrap();
                            let want_sparse_u = u < 64 && (sparse_mask & (1u64 << u)) != 0;
                            if let Some((kr, kp)) = self.slot_qsa_ptrs(seqs[u], kv_idx) {
                                let sel_ok = qsa.run_multi_slot_select_slice(
                                    s, li, kr, kp, slot_cap, off, ku,
                                    d_pos_p, d_kv_pos_p,
                                    d_p0_u, pos0_u as i32, layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset, want_sparse_u,
                                );
                                if want_sparse_u && sel_ok {
                                    qsa_ran = unsafe {
                                        if use_tq {
                                            qsa.run_sparse_tq(s, (self.q_buf.ptr as *const f32).add(off * q_stride), kc as *const u32, vc as *const u32, d_anc_ptr, (self.attn_out.ptr as *mut f32).add(off * q_stride), d_p0_u, pos0_u as i32, ku, self.cfg.n_head as i32, self.cfg.n_head_kv as i32, self.cfg.head_dim as i32, self.cfg.attn_logit_softcap, self.kv_tq_bits, true)
                                        } else {
                                            qsa.run_sparse_f16_ctx(s, (self.q_buf.ptr as *const f32).add(off * q_stride), kc as *const u16, vc as *const u16, d_anc_ptr, (self.attn_out.ptr as *mut f32).add(off * q_stride), d_p0_u, pos0_u as i32, ku, self.cfg.n_head as i32, self.cfg.n_head_kv as i32, self.cfg.head_dim as i32, slot_cap, self.cfg.attn_logit_softcap, true)
                                        }
                                    };
                                }
                            }
                        }
                        if !qsa_ran && !gqa_batched {
                            unsafe {
                                if use_tq {
                                    if use_dpos {
                                        ops_ext::rad_llm_gqa_batch_tq_dpos(s, (self.q_buf.ptr as *const f32).add(off * q_stride), kc as *const u32, vc as *const u32, d_anc_ptr, (self.attn_out.ptr as *mut f32).add(off * q_stride), d_p0_u, ku as i32, self.cfg.n_head as i32, self.cfg.n_head_kv as i32, self.cfg.head_dim as i32, layer_swa, self.cfg.attn_logit_softcap, self.kv_tq_bits, 1);
                                    } else {
                                        ops_ext::rad_llm_gqa_batch_tq(s, (self.q_buf.ptr as *const f32).add(off * q_stride), kc as *const u32, vc as *const u32, d_anc_ptr, (self.attn_out.ptr as *mut f32).add(off * q_stride), pos0_u as i32, ku as i32, self.cfg.n_head as i32, self.cfg.n_head_kv as i32, self.cfg.head_dim as i32, layer_swa, self.cfg.attn_logit_softcap, self.kv_tq_bits, 1);
                                    }
                                } else if use_dpos {
                                    ops_ext::rad_llm_gqa_tree_dpos(s, (self.q_buf.ptr as *const f32).add(off * q_stride), kc as *const u16, vc as *const u16, d_anc_ptr, (self.attn_out.ptr as *mut f32).add(off * q_stride), d_p0_u, ku as i32, self.cfg.n_head as i32, self.cfg.n_head_kv as i32, self.cfg.head_dim as i32, slot_cap as i32, layer_swa, self.cfg.attn_logit_softcap);
                                } else {
                                    ops_ext::rad_llm_gqa_tree(s, (self.q_buf.ptr as *const f32).add(off * q_stride), kc as *const u16, vc as *const u16, d_anc_ptr, (self.attn_out.ptr as *mut f32).add(off * q_stride), pos0_u as i32, ku as i32, self.cfg.n_head as i32, self.cfg.n_head_kv as i32, self.cfg.head_dim as i32, slot_cap as i32, layer_swa, self.cfg.attn_logit_softcap);
                                }
                            }
                        }
                    }
                    }
                    let mut wo_q8_ready = false;
                    if gqa.q_has_gate {
                        if !cfg!(target_os = "macos") && !gqa.rot_o && matches!(gqa.wo.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && (q_stride & 31) == 0 {
                            unsafe { ops_ext::rad_llm_head_gate_mul(s, self.attn_out.ptr as *mut f32, self.head_gate_buf.ptr as *const f32, self.xq_buf.ptr, self.cfg.n_head as i32, self.cfg.head_dim as i32, b as i32, 2); }
                            wo_q8_ready = true;
                        } else {
                            unsafe { ops_ext::rad_llm_elem_gate_mul(s, self.attn_out.ptr as *mut f32, self.head_gate_buf.ptr as *const f32, q_stride as i32, b as i32); }
                        }
                    } else if let Some(ref ag) = gqa.attn_gate {
                        if ag.n_out == q_stride {
                            unsafe { ops_ext::rad_llm_elem_gate_mul(s, self.attn_out.ptr as *mut f32, self.head_gate_buf.ptr as *const f32, q_stride as i32, b as i32); }
                        } else {
                            unsafe { ops_ext::rad_llm_head_gate_mul(s, self.attn_out.ptr as *mut f32, self.head_gate_buf.ptr as *const f32, self.xq_buf.ptr, self.cfg.n_head as i32, self.cfg.head_dim as i32, b as i32, 0); }
                        }
                    }
                    let wo_in = if gqa.rot_o {
                        if let Some(ref h) = self.hadamard {
                            unsafe { ops_ext::rad_llm_fwht(s, self.attn_out.ptr as *const f32, h.signs_ptr(gqa.wo.n_in), self.rot_buf.ptr as *mut f32, gqa.wo.n_in as i32, b as i32, h.block_size as i32, h.fwd_mode(), 0, 0, 0); }
                            self.rot_buf.ptr as *const f32
                        } else {
                            self.attn_out.ptr as *const f32
                        }
                    } else {
                        self.attn_out.ptr as *const f32
                    };
                    if wo_q8_ready {
                        gqa.wo.matmul_prequant(s, self.xq_buf.ptr, wo_in, self.proj_out.ptr as *mut f32, b)?;
                    } else {
                        gqa.wo.matmul(s, wo_in, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                    }
                }
                _ => anyhow::bail!("unsupported attn in multi spec"),
            }

            let pan_ptr = layer.post_attn_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
            let ffn_rot_in = matches!(&layer.ffn, StdFfn::Dense(mlp) if mlp.rot_in);
            let mut ffn_q8_ready = false;
            if self.tp_world > 1 { self.maybe_tp_allreduce(s, self.proj_out.ptr as *mut f32, b * n_embd, (global_li * 2) as u32)?; }
            if let Some(ref hc) = self.hc {
                ffn_q8_ready = hc.post_attn_pre_ffn(s, li, &self.proj_out, &self.norm_buf, self.xq_buf.ptr, b, self.cfg.rms_eps, self.cfg.norm_weight_offset, matches!(layer.ffn, StdFfn::MoeStacked(_)) || !ffn_rot_in)?;
            } else {
                unsafe { ops_ext::rad_llm_post_res_rmsnorm_q8(s, self.cur.ptr as *mut f32, self.proj_out.ptr as *const f32, pan_ptr, layer.ffn_norm.ptr as *const f32, self.norm_buf.ptr as *mut f32, self.xq_buf.ptr, n_embd_i, b as i32, self.cfg.rms_eps, self.cfg.norm_weight_offset, self.post_norm_flag()); }
            }

            let mut hc_post_ffn_done = false;
            match &layer.ffn {
                StdFfn::Dense(mlp) => {
                    let ffn_x_ptr = if mlp.rot_in {
                        if let Some(ref h) = self.hadamard {
                            unsafe { ops_ext::rad_llm_fwht(s, self.norm_buf.ptr as *const f32, h.signs_ptr(n_embd), self.rot_buf.ptr as *mut f32, n_embd_i, b as i32, h.block_size as i32, h.fwd_mode(), 0, 0, 0); }
                            self.rot_buf.ptr as *const f32
                        } else {
                            self.norm_buf.ptr as *const f32
                        }
                    } else {
                        self.norm_buf.ptr as *const f32
                    };
                    if (!ffn_q8_ready || mlp.rot_in) && matches!(mlp.w_gate.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) {
                        unsafe { ops::rad_quantize_q8_1(s, ffn_x_ptr, self.xq_buf.ptr, n_embd_i, b as i32); }
                    }
                    Self::run_dense_mlp_on(s, mlp, self.hadamard.as_ref(), self.xq_buf.ptr, ffn_x_ptr, self.rot_buf.ptr as *mut f32, self.gate_buf.ptr as *mut f32, self.up_buf.ptr as *mut f32, self.act_buf.ptr as *mut f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b, act_i)?;
                }
                StdFfn::MoeStacked(moe) => {
                    let sc = self.stacked_moe_scratch.as_ref().ok_or_else(|| anyhow::anyhow!("missing stacked moe scratch"))?;
                    let dst_routed = if moe.shared.is_some() { &self.moe_accum } else { &self.proj_out };
                    let defer_moe_red = b >= 2
                        && moe.shared.is_some()
                        && moe.shared_gate.is_some()
                        && self.tp_world <= 1
                        && (n_embd & 3) == 0
                        && self.hc.as_ref().map_or(false, |h| h.hc_mult <= 4 && h.layers[li].ffn.fused_inject);
                    if defer_moe_red {
                        unsafe { ops_ext::rad_llm_moe_defer_reduce(self.moe_accum.ptr as *const f32, 1); }
                    }
                    let sh_fused = q4hc::run_stacked_moe_routed_with_shared(s, moe, sc, &self.cfg, &self.norm_buf, &self.xq_buf, &self.router_logits, dst_routed, &self.act_buf, &self.proj_out, b, act_i, ffn_q8_ready, None)?;
                    if defer_moe_red {
                        unsafe { ops_ext::rad_llm_moe_defer_reduce(std::ptr::null(), 0); }
                    }
                    if let Some(ref sh) = moe.shared {
                        if !sh_fused {
                            Self::run_dense_mlp_on(s, sh, self.hadamard.as_ref(), self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.rot_buf.ptr as *mut f32, self.gate_buf.ptr as *mut f32, self.up_buf.ptr as *mut f32, self.act_buf.ptr as *mut f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b, act_i)?;
                        }
                        if self.tp_world <= 1 { if let (Some(ref sg), Some(ref hc)) = (&moe.shared_gate, &self.hc) {
                            let need_cap_next = !use_block_input_tap && target_layer_ids.iter().any(|&lid| lid == li);
                            let can_fuse_next = li + 1 < self.layers.len()
                                && !need_cap_next
                                && self.ple.as_ref().map_or(true, |p| p.layer_slot_idx(global_li + 1).is_none());
                            if can_fuse_next && hc.try_post_ffn_shared_moe_next_norm(s, li, &self.norm_buf, sg, &self.proj_out, &self.moe_accum, self.xq_buf.ptr, b, self.cfg.rms_eps) {
                                hc_post_ffn_done = true;
                                hc_next_norm_done = true;
                            } else if hc.try_post_ffn_shared_moe(s, li, &self.norm_buf, sg, &self.proj_out, &self.moe_accum, b) {
                                hc_post_ffn_done = true;
                            }
                        } }
                        if !hc_post_ffn_done {
                            if let Some(ref sg) = moe.shared_gate {
                                q4hc::apply_shared_expert_gate_dev(s, &self.norm_buf, sg, &self.proj_out, n_embd, b)?;
                            }
                            unsafe { ops_ext::rad_llm_res_add_batch(s, self.proj_out.ptr as *mut f32, self.moe_accum.ptr as *const f32, n_embd_i, b as i32); }
                        }
                    }
                }
                _ => anyhow::bail!("unsupported ffn in multi spec"),
            }

            if !hc_post_ffn_done && self.tp_world > 1 { self.maybe_tp_allreduce(s, self.proj_out.ptr as *mut f32, b * n_embd, (global_li * 2 + 1) as u32)?; }
            if let Some(ref hc) = self.hc {
                if !hc_post_ffn_done {
                    hc.post_sublayer(s, li, true, &self.proj_out, b)?;
                }
                if !use_block_input_tap {
                    if let Some(ci) = target_layer_ids.iter().position(|&lid| lid == li) {
                        hc.mean_collapse_to(s, unsafe { d_cap_ptr.add(ci * b * n_embd) }, b);
                    }
                }
            } else {
                let state_idx = li + 1;
                let cap_ci = target_layer_ids.iter().position(|&lid| lid + 1 == state_idx);
                if cap_ci.is_none() && li + 1 < self.layers.len() {
                    has_pending_res = true;
                    pending_post_ffn = layer.post_ffn_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                } else {
                    if let Some(ref pfn) = layer.post_ffn_norm {
                        unsafe { ops_ext::rad_llm_rmsnorm(s, self.proj_out.ptr as *const f32, pfn.ptr as *const f32, self.proj_out.ptr as *mut f32, n_embd_i, b as i32, self.cfg.post_norm_eps, self.cfg.norm_weight_offset); }
                    }
                    unsafe { ops_ext::rad_llm_res_add_batch(s, self.cur.ptr as *mut f32, self.proj_out.ptr as *const f32, n_embd_i, b as i32); }
                    if let Some(ci) = cap_ci {
                        unsafe {
                            let dst = d_cap_ptr.add(ci * b * n_embd) as *mut core::ffi::c_void;
                            rad_hip::hipMemcpyAsync(dst, self.cur.ptr, b * n_embd * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                        }
                    }
                }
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
            unsafe { ops_ext::rad_llm_rmsnorm(s, self.cur.ptr as *const f32, self.out_norm.ptr as *const f32, self.norm_buf.ptr as *mut f32, n_embd_i, b as i32, self.cfg.rms_eps, self.cfg.norm_weight_offset); }
            self.norm_buf.ptr as *const f32
        };
        let head_x_ptr = if self.rot_lm_head {
            if let Some(ref h) = self.hadamard {
                unsafe { ops_ext::rad_llm_fwht(s, base_head_ptr, h.signs_ptr(n_embd), self.rot_buf.ptr as *mut f32, n_embd_i, b as i32, h.block_size as i32, h.fwd_mode(), 0, 0, 0); }
                self.rot_buf.ptr as *const f32
            } else {
                base_head_ptr
            }
        } else {
            base_head_ptr
        };

        let st = self.tree_state.as_ref().unwrap();
        let d_out_ptr = st.d_out_toks.ptr as *mut i32;
        let vocab = self.cfg.vocab_size;
        let mut screened_ok = false;
        if screen_in_body {
            if let (Some(ref head), Some(w_fmt)) = (&self.lm_head, self.lm_head_screen_fmt()) {
                let mut ok = true;
                let max_ch = if cfg!(target_os = "macos") || b >= 17 { 1024usize } else { 16usize };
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
                    let rc = unsafe {
                        ops_ext::rad_llm_lm_head_screen_sample(
                            s,
                            head.w.ptr as *const u8,
                            w_fmt,
                            xq_p,
                            row_x,
                            vocab as i32,
                            n_embd_i,
                            take as i32,
                            0,
                            0,
                            self.cfg.final_logit_softcap,
                            0.0,
                            if skip_rescore { -2 } else { 0 },
                            1.0,
                            0.0,
                            0,
                            d_out_ptr.add(r_off),
                            std::ptr::null_mut(),
                        )
                    };
                    if rc != 0 {
                        ok = false;
                        break;
                    }
                    r_off += take;
                }
                screened_ok = ok;
            }
        }
        Ok(screened_ok)
    }

    pub fn commit_multi_chains_async(
        &mut self,
        seqs: &[usize],
        offsets: &[usize],
        acc_lens: &[usize],
        acc_tokens: &[Vec<i32>],
    ) -> Result<()> {
        let n_users = seqs.len();
        if let Some(tt) = self.tt_qwen4.clone() {
            let seq_ids_i32: Vec<i32> = seqs.iter().map(|&sq| sq as i32).collect();
            if tt.supports_batch_spec() {
                let acc_lens_i32: Vec<i32> = acc_lens.iter().map(|&a| (a.clamp(1, 4)) as i32).collect();
                tt.commit_batch_spec(&seq_ids_i32, &acc_lens_i32)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
            } else {
                let acc_lens_i32: Vec<i32> = acc_lens.iter().map(|&a| (a.clamp(1, 2)) as i32).collect();
                tt.commit_batch_pair(&seq_ids_i32, &acc_lens_i32)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
            }
            for u in 0..n_users {
                let sq = seqs[u];
                let n_acc = acc_lens[u];
                if sq == 0 {
                    self.pos += n_acc;
                } else if let Some(ref mut m) = self.multi {
                    m.extra[sq - 1].pos += n_acc;
                }
                if u < acc_tokens.len() && !acc_tokens[u].is_empty() {
                    self.tt_advance_ple_prev(sq, &acc_tokens[u]);
                }
            }
            return Ok(());
        }
        if let Some(tt) = self.tt_muse() {
            let seq_ids_i32: Vec<i32> = seqs.iter().map(|&sq| sq as i32).collect();
            let acc_lens_i32: Vec<i32> = acc_lens.iter().map(|&a| (a.clamp(1, 4)) as i32).collect();
            tt.commit_batch_spec(&seq_ids_i32, &acc_lens_i32)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            for u in 0..n_users {
                let sq = seqs[u];
                let n_acc = acc_lens[u];
                if sq == 0 {
                    self.pos += n_acc;
                } else if let Some(ref mut m) = self.multi {
                    m.extra[sq - 1].pos += n_acc;
                }
            }
            return Ok(());
        }
        let st = self.tree_state.as_ref().ok_or_else(|| anyhow::anyhow!("missing tree state"))?;
        let d_path_ptr = st.d_path.ptr as *const i32;
        let s = self.stream;
        let n_embd = self.cfg.n_embd;
        let head_base = self.verify_head_x_ptr();
        let n_taps = self.anchor_tap_layers.len();
        let cap_b = st.cap_b;
        let cap_ptr_opt = if n_taps > 0 && st.cap_n_layers >= n_taps {
            st.d_cap_feats.as_ref().map(|b| b.ptr as *const f32)
        } else {
            None
        };
        for u in 0..n_users {
            if acc_lens[u] > 0 {
                let nid = offsets[u] + acc_lens[u] - 1;
                let sq = seqs[u];
                let dst = if sq == 0 {
                    self.d_anchor_h.ptr
                } else {
                    self.multi.as_ref().unwrap().extra[sq - 1].d_anchor_h.ptr
                };
                unsafe {
                    rad_hip::hipMemcpyAsync(
                        dst,
                        head_base.add(nid * n_embd) as *const core::ffi::c_void,
                        n_embd * 4,
                        rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                        s,
                    );
                    if let Some(base_src) = cap_ptr_opt {
                        let dst_taps_opt = if sq == 0 {
                            self.d_anchor_taps.as_ref().map(|b| b.ptr as *mut f32)
                        } else {
                            self.multi.as_ref().unwrap().extra[sq - 1].d_anchor_taps.as_ref().map(|b| b.ptr as *mut f32)
                        };
                        if let Some(base_dst) = dst_taps_opt {
                            if nid < cap_b {
                                let nid_i32 = nid as i32;
                                if ops_ext::rad_llm_cap_gather_f32(
                                    s,
                                    base_src,
                                    base_dst,
                                    &nid_i32,
                                    cap_b as i32,
                                    n_embd as i32,
                                    n_taps as i32,
                                    1,
                                ) != 0
                                {
                                    for ci in 0..n_taps {
                                        rad_hip::hipMemcpyAsync(
                                            base_dst.add(ci * n_embd) as *mut core::ffi::c_void,
                                            base_src.add((ci * cap_b + nid) * n_embd) as *const core::ffi::c_void,
                                            n_embd * 4,
                                            rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                                            s,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some(ref mut ple) = self.ple {
            let offs_i: Vec<i32> = offsets.iter().map(|&o| o as i32).collect();
            let accs_i: Vec<i32> = acc_lens.iter().map(|&a| a as i32).collect();
            let mut conv_ptrs: Vec<*mut f32> = Vec::with_capacity(n_users);
            for pidx in 0..ple.layers.len() {
                conv_ptrs.clear();
                for &sq in seqs {
                    let conv_ptr = if sq == 0 {
                        ple.layers[pidx].conv_state.ptr as *mut f32
                    } else {
                        self.multi.as_ref().unwrap().extra[sq - 1].ple_conv_states[pidx].ptr as *mut f32
                    };
                    conv_ptrs.push(conv_ptr);
                }
                if !(n_users >= 2 && ple.commit_multi_chains_gpu(s, pidx, d_path_ptr, &conv_ptrs, &offs_i, &accs_i)) {
                    for u in 0..n_users {
                        ple.commit_multi_chain_gpu(s, pidx, d_path_ptr, conv_ptrs[u], offsets[u], acc_lens[u]);
                    }
                }
            }
            for u in 0..n_users {
                let sq = seqs[u];
                if sq == 0 {
                    ple.commit_tree_cpu(&acc_tokens[u]);
                } else if let Some(ref mut m) = self.multi {
                    crate::arch::ple::PleState::commit_prev_slice(&mut m.extra[sq - 1].ple_prev_tokens, &acc_tokens[u]);
                }
            }
        }
        let can_defer_gdn = n_users >= 1
            && n_users <= 256
            && std::env::var("RAD_MULTI_LAZY_GDN").map(|v| v != "0").unwrap_or(true)
            && !st.gdn_saved_alt.is_empty()
            && self.layers.iter().all(|l| match &l.attn {
                StdAttn::Gdn(g) => g.head_dim == 128 && g.d_conv == 4,
                _ => true,
            });
        if can_defer_gdn {
            if let Some(ref mut st_m) = self.tree_state {
                let bank = st_m.gdn_cur_bank;
                st_m.gdn_pending = Some(crate::arch::standard_tree::PendingMultiGdn {
                    bank,
                    seqs: seqs.to_vec(),
                    offsets: offsets.to_vec(),
                    acc_lens: acc_lens.to_vec(),
                    path: None,
                });
                st_m.gdn_cur_bank ^= 1;
            }
        } else {
            let gdn_eps = if self.cfg.arch_name.contains("qwen4") { -self.cfg.rms_eps } else { self.cfg.rms_eps };
            let gs_slice = if st.gdn_cur_bank == 1 && !st.gdn_saved_alt.is_empty() { &st.gdn_saved_alt } else { &st.gdn_saved };
            for gs in gs_slice {
                let li = gs.layer_idx;
                if let StdAttn::Gdn(ref gdn) = self.layers[li].attn {
                    let conv_dim = gdn.n_k_heads * gdn.head_dim * 2 + gdn.n_v_heads * gdn.head_dim;
                    let nk_arg = if gdn.v_grouped { -(gdn.n_k_heads as i32) } else { gdn.n_k_heads as i32 };
                    let mut commit_batched = false;
                    if n_users >= 2 && n_users <= 256 && gdn.head_dim == 128 && gdn.d_conv <= 8 {
                        let mut c_ptrs = vec![std::ptr::null_mut::<f32>(); n_users];
                        let mut s_ptrs = vec![std::ptr::null_mut::<f32>(); n_users];
                        let mut offs_i = vec![0i32; n_users];
                        let mut accs_i = vec![0i32; n_users];
                        let mut ok_p = true;
                        for u in 0..n_users {
                            match (self.slot_conv_ptr(seqs[u], li), self.slot_gdn_ssm_ptr(seqs[u], li)) {
                                (Some(cp), Some(sp)) => {
                                    c_ptrs[u] = cp;
                                    s_ptrs[u] = sp;
                                    offs_i[u] = offsets[u] as i32;
                                    accs_i[u] = acc_lens[u] as i32;
                                }
                                _ => { ok_p = false; break; }
                            }
                        }
                        if ok_p {
                            commit_batched = unsafe {
                                ops_ext::rad_llm_gdn_commit_path_multi(
                                    s, gs.qkv_raw.ptr as *const f32, gs.qkv_conv.ptr as *const f32,
                                    gs.alpha.ptr as *const f32, gs.beta.ptr as *const f32,
                                    gdn.ssm_a.ptr as *const f32, gdn.ssm_dt.ptr as *const f32,
                                    c_ptrs.as_ptr(), s_ptrs.as_ptr(), offs_i.as_ptr(), accs_i.as_ptr(),
                                    conv_dim as i32, gdn.d_conv as i32, nk_arg, gdn.n_v_heads as i32,
                                    gdn.head_dim as i32, n_users as i32, gdn_eps,
                                ) == 0
                            };
                        }
                    }
                    if !commit_batched {
                        for u in 0..n_users {
                            let n_acc = acc_lens[u];
                            if n_acc == 0 {
                                continue;
                            }
                            let off = offsets[u];
                            let c_st = self.slot_conv_ptr(seqs[u], li).ok_or_else(|| anyhow::anyhow!("missing gdn conv"))?;
                            let s_st = self.slot_gdn_ssm_ptr(seqs[u], li).ok_or_else(|| anyhow::anyhow!("missing gdn ssm"))?;
                            unsafe {
                                ops_ext::rad_llm_gdn_commit_path(
                                    s,
                                    (gs.qkv_raw.ptr as *const f32).add(off * conv_dim),
                                    (gs.qkv_conv.ptr as *const f32).add(off * conv_dim),
                                    (gs.alpha.ptr as *const f32).add(off * gdn.n_v_heads),
                                    (gs.beta.ptr as *const f32).add(off * gdn.n_v_heads),
                                    gdn.ssm_a.ptr as *const f32,
                                    gdn.ssm_dt.ptr as *const f32,
                                    d_path_ptr,
                                    c_st,
                                    s_st,
                                    conv_dim as i32,
                                    gdn.d_conv as i32,
                                    nk_arg,
                                    gdn.n_v_heads as i32,
                                    gdn.head_dim as i32,
                                    n_acc as i32,
                                    gdn_eps,
                                );
                            }
                        }
                    }
                }
            }
        }
        for u in 0..n_users {
            let sq = seqs[u];
            if sq == 0 {
                self.pos += acc_lens[u];
            } else if let Some(ref mut m) = self.multi {
                m.extra[sq - 1].pos += acc_lens[u];
            }
        }
        Ok(())
    }

    pub(crate) fn flush_pending_multi_gdn_commit(&mut self) {
        let pend = match self.tree_state.as_mut().and_then(|st| st.gdn_pending.take()) {
            Some(p) => p,
            None => return,
        };
        let n_users = pend.seqs.len();
        if n_users == 0 || n_users > 256 {
            return;
        }
        let s = self.stream;
        let gdn_eps = if self.cfg.arch_name.contains("qwen4") { -self.cfg.rms_eps } else { self.cfg.rms_eps };
        if let Some(ref p_vec) = pend.path {
            let n_acc = p_vec.len().min(pend.acc_lens.get(0).copied().unwrap_or(0));
            if n_acc == 0 {
                return;
            }
            let d_path_ptr = {
                let st = match self.tree_state.as_mut() {
                    Some(x) => x,
                    None => return,
                };
                let pb = unsafe { std::slice::from_raw_parts(p_vec.as_ptr() as *const u8, n_acc * 4) };
                if dev_copy_from(&mut st.d_path, pb, Some(s)).is_err() {
                    return;
                }
                st.d_path.ptr as *const i32
            };
            let st = match self.tree_state.as_ref() {
                Some(x) => x,
                None => return,
            };
            let gs_slice = if pend.bank == 1 && !st.gdn_saved_alt.is_empty() { &st.gdn_saved_alt } else { &st.gdn_saved };
            let sq = pend.seqs[0];
            for gs in gs_slice {
                let li = gs.layer_idx;
                if let StdAttn::Gdn(ref gdn) = self.layers[li].attn {
                    let conv_dim = gdn.n_k_heads * gdn.head_dim * 2 + gdn.n_v_heads * gdn.head_dim;
                    let nk_arg = if gdn.v_grouped { -(gdn.n_k_heads as i32) } else { gdn.n_k_heads as i32 };
                    if let (Some(cp), Some(sp)) = (self.slot_conv_ptr(sq, li), self.slot_gdn_ssm_ptr(sq, li)) {
                        unsafe {
                            ops_ext::rad_llm_gdn_commit_path(
                                s, gs.qkv_raw.ptr as *const f32, gs.qkv_conv.ptr as *const f32,
                                gs.alpha.ptr as *const f32, gs.beta.ptr as *const f32,
                                gdn.ssm_a.ptr as *const f32, gdn.ssm_dt.ptr as *const f32,
                                d_path_ptr, cp, sp, conv_dim as i32, gdn.d_conv as i32,
                                nk_arg, gdn.n_v_heads as i32, gdn.head_dim as i32, n_acc as i32, gdn_eps,
                            );
                        }
                    }
                }
            }
            return;
        }
        let st = match self.tree_state.as_ref() {
            Some(x) => x,
            None => return,
        };
        let gs_slice = if pend.bank == 1 && !st.gdn_saved_alt.is_empty() { &st.gdn_saved_alt } else { &st.gdn_saved };
        for gs in gs_slice {
            let li = gs.layer_idx;
            if let StdAttn::Gdn(ref gdn) = self.layers[li].attn {
                let conv_dim = gdn.n_k_heads * gdn.head_dim * 2 + gdn.n_v_heads * gdn.head_dim;
                let nk_arg = if gdn.v_grouped { -(gdn.n_k_heads as i32) } else { gdn.n_k_heads as i32 };
                let mut c_ptrs = vec![std::ptr::null_mut::<f32>(); n_users];
                let mut s_ptrs = vec![std::ptr::null_mut::<f32>(); n_users];
                let mut offs_i = vec![0i32; n_users];
                let mut accs_i = vec![0i32; n_users];
                let mut ok_p = true;
                for u in 0..n_users {
                    match (self.slot_conv_ptr(pend.seqs[u], li), self.slot_gdn_ssm_ptr(pend.seqs[u], li)) {
                        (Some(cp), Some(sp)) => {
                            c_ptrs[u] = cp;
                            s_ptrs[u] = sp;
                            offs_i[u] = pend.offsets[u] as i32;
                            accs_i[u] = pend.acc_lens[u] as i32;
                        }
                        _ => { ok_p = false; break; }
                    }
                }
                if ok_p {
                    unsafe {
                        ops_ext::rad_llm_gdn_commit_path_multi(
                            s, gs.qkv_raw.ptr as *const f32, gs.qkv_conv.ptr as *const f32,
                            gs.alpha.ptr as *const f32, gs.beta.ptr as *const f32,
                            gdn.ssm_a.ptr as *const f32, gdn.ssm_dt.ptr as *const f32,
                            c_ptrs.as_ptr(), s_ptrs.as_ptr(), offs_i.as_ptr(), accs_i.as_ptr(),
                            conv_dim as i32, gdn.d_conv as i32, nk_arg, gdn.n_v_heads as i32,
                            gdn.head_dim as i32, n_users as i32, gdn_eps,
                        );
                    }
                }
            }
        }
    }

    pub fn prefill_multi_seqs(&mut self, seqs: &[usize], prompts: &[&[i32]], dr_opt: Option<&mut UBTreeDrafter>) -> Result<Vec<i32>> {
        self.prefill_multi_seqs_ext(seqs, prompts, dr_opt, None)
    }

    pub fn prefill_multi_seqs_ext(
        &mut self,
        seqs: &[usize],
        prompts: &[&[i32]],
        mut dr_opt: Option<&mut UBTreeDrafter>,
        mut ds_opt: Option<&mut crate::dstreamer::DStreamerDrafter>,
    ) -> Result<Vec<i32>> {
        if self.tt_qwen4.is_some() || self.tt_muse().is_some() {
            let n_users = seqs.len();
            if n_users == 0 || n_users != prompts.len() {
                anyhow::bail!("invalid prefill_multi_seqs args");
            }
            let mut first_toks = Vec::with_capacity(n_users);
            for u in 0..n_users {
                let sq = seqs[u];
                if let Some(ref mut ds) = ds_opt {
                    ds.reset_ring_seq(sq);
                }
                first_toks.push(self.prefill_seq(sq, prompts[u])?);
            }
            return Ok(first_toks);
        }
        let _bf16_guard = Bf16SuppressGuard::enter();
        self.flush_pending_multi_gdn_commit();
        let n_users = seqs.len();
        if n_users == 0 || n_users != prompts.len() || !self.supports_multi_spec() {
            anyhow::bail!("invalid prefill_multi_seqs args");
        }
        for &sq in seqs {
            self.mark_slot_dirty(sq);
        }
        let max_s = self.multi.as_ref().map(|m| m.max_seqs).unwrap_or(1);
        let total_pf_b: usize = prompts.iter().map(|p| p.len()).sum();
        let gdn_fresh_batched = cfg!(target_os = "macos")
            && n_users >= 2
            && n_users <= 256
            && total_pf_b < 65535
            && self.layers.iter().all(|l| match &l.attn {
                StdAttn::Gdn(g) => g.head_dim == 128 && g.d_conv == 4,
                StdAttn::Gqa(_) => true,
                _ => false,
            });
        if gdn_fresh_batched {
            if let Some(ref mut eng) = self.dsv41_engram {
                eng.reset();
            }
            self.reset_looped();
        }
        let mut offsets = Vec::with_capacity(n_users);
        let mut lengths = Vec::with_capacity(n_users);
        let mut toks_flat = Vec::new();
        let mut pos_flat = Vec::new();
        for u in 0..n_users {
            let sq = seqs[u];
            if sq >= max_s || prompts[u].is_empty() || prompts[u].len() >= self.slot_max_ctx(sq) {
                anyhow::bail!("invalid seq/prompt in prefill_multi_seqs");
            }
            if gdn_fresh_batched {
                if sq == 0 {
                    self.pos = 0;
                    if let Some(ref mut ple) = self.ple {
                        let _ = ple.reset(self.stream);
                    }
                } else if let Some(ref mut m) = self.multi {
                    let slot = &mut m.extra[sq - 1];
                    slot.pos = 0;
                    slot.ple_prev_tokens.fill(0);
                    for buf in &slot.ple_conv_states {
                        let n = (buf.len / 4) as i32;
                        unsafe { ops::rad_zero_f32(self.stream, buf.ptr as *mut f32, n) };
                    }
                }
            } else {
                self.reset_seq(sq);
            }
            if let Some(ref mut dr) = dr_opt {
                dr.reset_seq(sq);
            }
            if let Some(ref mut ds) = ds_opt {
                ds.reset_ring_seq(sq);
            }
            offsets.push(toks_flat.len());
            lengths.push(prompts[u].len());
            for (j, &tk) in prompts[u].iter().enumerate() {
                toks_flat.push(tk);
                pos_flat.push(j as i32);
            }
        }
        let b = toks_flat.len();
        if b > self.max_batch {
            anyhow::bail!("prefill_multi_seqs b={b} > max_batch={}", self.max_batch);
        }
        let s = self.stream;
        let n_embd = self.cfg.n_embd;
        let n_embd_i = n_embd as i32;
        let target_layer_ids: Vec<usize> = if let Some(ref dr) = dr_opt {
            dr.target_layer_ids.clone()
        } else if let Some(ref ds) = ds_opt {
            if ds.has_tap_ring() { ds.cfg.tap_layers.clone() } else { Vec::new() }
        } else {
            Vec::new()
        };
        let mut d_cap_ptr: *mut f32 = std::ptr::null_mut();
        if !target_layer_ids.is_empty() {
            self.ensure_tree_state(64)?;
            let n_cap = target_layer_ids.len();
            let st = self.tree_state.as_mut().unwrap();
            let need_bytes = n_cap * b * n_embd * 4;
            let need_cap = st.d_cap_feats.as_ref().map(|buf| buf.len < need_bytes).unwrap_or(true) || st.cap_n_layers < n_cap;
            if need_cap {
                let cap_b_alloc = self.max_batch.min(2048).max(b).max(64);
                st.d_cap_feats = Some(dev_alloc(n_cap * cap_b_alloc * n_embd * 4)?);
                st.cap_n_layers = n_cap;
                st.verify_graphs.clear();
                st.verify_graph_warmed.clear();
                st.commit_graphs.clear();
                st.multi_verify_graphs.clear();
                st.multi_verify_warmed.clear();
            }
            st.cap_b = b;
            d_cap_ptr = st.d_cap_feats.as_ref().unwrap().ptr as *mut f32;
        }
        let use_block_input_tap = self.use_hc_block_input_tap();
        let tb = unsafe { std::slice::from_raw_parts(toks_flat.as_ptr() as *const u8, b * 4) };
        let pb = unsafe { std::slice::from_raw_parts(pos_flat.as_ptr() as *const u8, b * 4) };
        dev_copy_from(&mut self.d_toks, tb, Some(s))?;
        dev_copy_from(&mut self.d_pos, pb, Some(s))?;
        dev_copy_from(&mut self.d_kv_pos, pb, Some(s))?;
        if let Some(ref mut ple) = self.ple {
            for u in 0..n_users {
                let sq = seqs[u];
                if sq == 0 {
                    ple.fill_multi_chain_slot(offsets[u], prompts[u], None);
                    ple.commit_tree_cpu(prompts[u]);
                } else if let Some(ref mut m) = self.multi {
                    ple.fill_multi_chain_slot(offsets[u], prompts[u], Some(&m.extra[sq - 1].ple_prev_tokens));
                    crate::arch::ple::PleState::commit_prev_slice(&mut m.extra[sq - 1].ple_prev_tokens, prompts[u]);
                }
            }
            ple.upload_multi_emb(s, b)?;
        }
        self.embed_tokens_into_dev_on(s, self.d_toks.ptr as *const i32, self.cur.ptr as *mut f32, b)?;
        unsafe {
            if self.inv_embd {
                if let Some(ref h) = self.hadamard {
                    ops_ext::rad_llm_fwht(s, self.cur.ptr as *const f32, h.signs_ptr(n_embd), self.cur.ptr as *mut f32, n_embd_i, b as i32, h.block_size as i32, h.inv_mode(), 0, 0, 0);
                }
            }
        }
        if let Some(ref hc) = self.hc {
            hc.init_from_embd(s, &self.cur, b)?;
        }
        let neox = if self.cfg.rope_neox { 1 } else { 0 };
        let act_i = self.cfg.act_kind as i32;
        let q_stride = self.cfg.n_head * self.cfg.head_dim;
        let kv_stride = self.cfg.n_head_kv * self.cfg.head_dim;
        let use_tq = self.kv_tq_bits > 0;
        let mut has_pending_res = false;
        let mut pending_post_ffn: *const f32 = std::ptr::null();
        let mut hc_next_norm_done = false;
        let mut hc_bf16_on = false;
        let allow_hc_bf16 = b >= 64 && self.tp_world <= 1 && self.looped.is_none() && (use_block_input_tap || d_cap_ptr.is_null()) && (2..self.layers.len()).all(|k| self.ple.as_ref().map_or(true, |p| p.layer_slot_idx(self.layer_offset + k).is_none()));
        if let Some(ref hc) = self.hc { hc.clear_prefill_bf16(s); }
        for li in 0..self.layers.len() {
            let global_li = self.layer_offset + li;
            if let (Some(ref hc), Some(ref ple)) = (&self.hc, &self.ple) {
                if let Some(pidx) = ple.layer_slot_idx(global_li) {
                    let mut conv_ptrs: Vec<*mut f32> = Vec::with_capacity(n_users);
                    for &sq in seqs {
                        let ptr = if sq == 0 {
                            ple.layers[pidx].conv_state.ptr as *mut f32
                        } else {
                            self.multi.as_ref().unwrap().extra[sq - 1].ple_conv_states[pidx].ptr as *mut f32
                        };
                        conv_ptrs.push(ptr);
                    }
                    ple.apply_multi_prefill(s, global_li, &hc.streams, self.xq_buf.ptr, &conv_ptrs, &offsets, &lengths, b, self.cfg.rms_eps)?;
                }
            }
            let kv_idx = if self.kv.len() == 1 { 0 } else { li };
            let is_swa = self.cfg.layer_is_swa.get(global_li).copied().unwrap_or(false);
            let layer_swa = if is_swa { self.cfg.swa_window as i32 } else { 0 };
            let no_rope = self.cfg.layer_no_rope.get(global_li).copied().unwrap_or(false);
            let layer_rope_dim = if no_rope { 0 } else if !is_swa && self.cfg.rope_full_head_split { self.cfg.rope_dim_full as i32 } else { self.cfg.rope_dim as i32 };
            let layer_neox = if !is_swa && self.cfg.rope_full_head_split { 2 } else { neox };
            let layer_theta = if is_swa { self.cfg.rope_theta_local } else { self.cfg.rope_theta };
            let layer = &self.layers[li];
            let attn_rot_in = match &layer.attn {
                StdAttn::Gqa(gqa) => gqa.rot_in,
                StdAttn::Gdn(gdn) => gdn.rot_in,
                _ => false,
            };
            let attn_needs_q8 = match &layer.attn {
                StdAttn::Gqa(gqa) => matches!(gqa.wq.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) || self.qsa.is_some(),
                StdAttn::Gdn(gdn) => matches!(gdn.wqkv.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0),
                _ => true,
            };
            let delta_ptr = if has_pending_res { self.proj_out.ptr as *const f32 } else { std::ptr::null() };
            let post_ptr = if has_pending_res { pending_post_ffn } else { std::ptr::null() };
            let mut hc_attn_q8_ready = false;
            if let Some(ref hc) = self.hc {
                #[cfg(target_os = "macos")]
                if hc_bf16_on && b >= 512 && !attn_rot_in && attn_needs_q8 && (d_cap_ptr.is_null() || !use_block_input_tap) && matches!(layer.attn, StdAttn::Gdn(_) | StdAttn::Gqa(_)) {
                    unsafe { ops_ext::rad_mtl_expect_f16_out(self.norm_buf.ptr); }
                }
                if hc_next_norm_done {
                    hc_attn_q8_ready = hc.pre_sublayer_from_normed(s, li, false, &self.norm_buf, self.xq_buf.ptr, b, attn_needs_q8 && !attn_rot_in)?;
                    hc_next_norm_done = false;
                } else {
                    hc_attn_q8_ready = hc.pre_sublayer(s, li, false, &self.norm_buf, self.xq_buf.ptr, b, self.cfg.rms_eps, self.cfg.norm_weight_offset, attn_needs_q8 && !attn_rot_in)?;
                }
                hc.sync_prefill_bf16(s, b, li, self.layers.len(), allow_hc_bf16, &mut hc_bf16_on);
                if !d_cap_ptr.is_null() && use_block_input_tap {
                    if let Some(ci) = target_layer_ids.iter().position(|&lid| lid + 1 == li) {
                        unsafe {
                            let dst = d_cap_ptr.add(ci * b * n_embd);
                            if ops_ext::rad_llm_cap_gather_f32(s, self.norm_buf.ptr as *const f32, dst, std::ptr::null(), 1, n_embd_i, -1, b as i32) != 0 {
                                rad_hip::hipMemcpyAsync(dst as *mut core::ffi::c_void, self.norm_buf.ptr, b * n_embd * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                            }
                        }
                    }
                }
            } else {
                unsafe { ops_ext::rad_llm_post_res_rmsnorm_q8(s, self.cur.ptr as *mut f32, delta_ptr, post_ptr, layer.attn_norm.ptr as *const f32, self.norm_buf.ptr as *mut f32, self.xq_buf.ptr, n_embd_i, b as i32, self.cfg.rms_eps, self.cfg.norm_weight_offset, 0); }
            }
            let attn_x_ptr = if attn_rot_in {
                if let Some(ref h) = self.hadamard {
                    unsafe { ops_ext::rad_llm_fwht(s, self.norm_buf.ptr as *const f32, h.signs_ptr(n_embd), self.rot_buf.ptr as *mut f32, n_embd_i, b as i32, h.block_size as i32, h.fwd_mode(), 0, 0, 0); }
                    self.rot_buf.ptr as *const f32
                } else {
                    self.norm_buf.ptr as *const f32
                }
            } else {
                self.norm_buf.ptr as *const f32
            };
            if attn_needs_q8 && !hc_attn_q8_ready {
                unsafe { ops::rad_quantize_q8_1(s, attn_x_ptr, self.xq_buf.ptr, n_embd_i, b as i32); }
            }
            has_pending_res = false;
            pending_post_ffn = std::ptr::null();
            match &layer.attn {
                StdAttn::Gdn(gdn) => {
                    let max_pf_ku = lengths.iter().copied().max().unwrap_or(0);
                    #[allow(unused_variables)]
                    let use_multi_gdn_f16 = cfg!(target_os = "macos") && b >= 512 && gdn_fresh_batched && max_pf_ku >= 24 && !gdn.rot_o && gdn.head_dim == 128 && gdn.d_conv == 4;
                    #[cfg(target_os = "macos")]
                    if use_multi_gdn_f16 {
                        unsafe { ops_ext::rad_mtl_expect_f16_out(self.bcx_buf.ptr); }
                    }
                    gdn.wqkv.matmul_prequant(s, self.xq_buf.ptr, attn_x_ptr, self.bcx_buf.ptr as *mut f32, b)?;
                    #[cfg(target_os = "macos")]
                    if use_multi_gdn_f16 && gdn.n_v_heads == 32 {
                        unsafe { ops_ext::rad_mtl_expect_f16_out(self.gdn_z_buf.ptr); }
                    }
                    gdn.wgate.matmul_prequant(s, self.xq_buf.ptr, attn_x_ptr, self.gdn_z_buf.ptr as *mut f32, b)?;
                    let pair_ab = gdn.walpha.fmt == LinearFormat::F32 && gdn.wbeta.fmt == LinearFormat::F32 && gdn.walpha.bias.is_none() && gdn.wbeta.bias.is_none() && (gdn.walpha.n_in & 3) == 0 && b >= 65
                        && unsafe { ops_ext::rad_llm_gemv_f16_pair_b4(s, gdn.walpha.w.ptr as *const f32, gdn.wbeta.w.ptr as *const f32, self.norm_buf.ptr as *const f32, self.gdn_alpha_buf.ptr as *mut f32, self.gdn_beta_buf.ptr as *mut f32, gdn.walpha.n_out as i32, gdn.wbeta.n_out as i32, gdn.walpha.n_in as i32, b as i32) == 0 };
                    if !pair_ab {
                        gdn.walpha.matmul(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, self.gdn_alpha_buf.ptr as *mut f32, b)?;
                        gdn.wbeta.matmul(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, self.gdn_beta_buf.ptr as *mut f32, b)?;
                    }
                    let conv_dim = gdn.n_k_heads * gdn.head_dim * 2 + gdn.n_v_heads * gdn.head_dim;
                    let v_dim = gdn.n_v_heads * gdn.head_dim;
                    let nk_arg = if gdn.v_grouped { -(gdn.n_k_heads as i32) } else { gdn.n_k_heads as i32 };
                    let gdn_eps = if self.cfg.arch_name.contains("qwen4") { -self.cfg.rms_eps } else { self.cfg.rms_eps };
                    let mut gdn_pf_batched = false;
                    if cfg!(target_os = "macos") && n_users >= 2 && n_users <= 256 && (max_pf_ku < 16 || gdn_fresh_batched) && gdn.head_dim == 128 && gdn.d_conv == 4 {
                        let mut c_ptrs = vec![std::ptr::null_mut::<f32>(); n_users];
                        let mut s_ptrs = vec![std::ptr::null_mut::<f32>(); n_users];
                        let mut offs_i = vec![0i32; n_users];
                        let mut lens_i = vec![0i32; n_users];
                        let mut ok_p = true;
                        for u in 0..n_users {
                            match (self.slot_conv_ptr(seqs[u], li), self.slot_gdn_ssm_ptr(seqs[u], li)) {
                                (Some(cp), Some(sp)) => {
                                    c_ptrs[u] = cp;
                                    s_ptrs[u] = sp;
                                    offs_i[u] = offsets[u] as i32;
                                    lens_i[u] = lengths[u] as i32;
                                }
                                _ => { ok_p = false; break; }
                            }
                        }
                        if ok_p {
                            gdn_pf_batched = unsafe {
                                ops_ext::rad_llm_gdn_recur_chain_multi_roll(
                                    s,
                                    std::ptr::null(),
                                    std::ptr::null(),
                                    std::ptr::null(),
                                    std::ptr::null(),
                                    std::ptr::null(),
                                    std::ptr::null(),
                                    self.bcx_buf.ptr as *const f32,
                                    gdn.conv_w.ptr as *const f32,
                                    self.gdn_qkv_conv_buf.ptr as *mut f32,
                                    self.gdn_z_buf.ptr as *const f32,
                                    self.gdn_alpha_buf.ptr as *const f32,
                                    self.gdn_beta_buf.ptr as *const f32,
                                    gdn.ssm_a.ptr as *const f32,
                                    gdn.ssm_dt.ptr as *const f32,
                                    gdn.ssm_norm.ptr as *const f32,
                                    c_ptrs.as_ptr(),
                                    s_ptrs.as_ptr(),
                                    offs_i.as_ptr(),
                                    lens_i.as_ptr(),
                                    self.attn_out.ptr as *mut f32,
                                    conv_dim as i32,
                                    if gdn_fresh_batched { -5 } else { -4 },
                                    nk_arg,
                                    gdn.n_v_heads as i32,
                                    gdn.head_dim as i32,
                                    n_users as i32,
                                    gdn_eps,
                                ) == 0
                            };
                        }
                    }
                    if !gdn_pf_batched {
                        for u in 0..n_users {
                            let off = offsets[u];
                            let ku = lengths[u];
                            let c_st = self.slot_conv_ptr(seqs[u], li).ok_or_else(|| anyhow::anyhow!("missing gdn conv"))?;
                            let s_st = self.slot_gdn_ssm_ptr(seqs[u], li).ok_or_else(|| anyhow::anyhow!("missing gdn ssm"))?;
                            unsafe {
                                ops_ext::rad_llm_gdn_conv_silu(s, (self.bcx_buf.ptr as *const f32).add(off * conv_dim), gdn.conv_w.ptr as *const f32, c_st, (self.gdn_qkv_conv_buf.ptr as *mut f32).add(off * conv_dim), conv_dim as i32, gdn.d_conv as i32, ku as i32);
                                ops_ext::rad_llm_gdn_recur_norm_gate(s, (self.gdn_qkv_conv_buf.ptr as *const f32).add(off * conv_dim), (self.gdn_z_buf.ptr as *const f32).add(off * v_dim), (self.gdn_alpha_buf.ptr as *const f32).add(off * gdn.n_v_heads), (self.gdn_beta_buf.ptr as *const f32).add(off * gdn.n_v_heads), gdn.ssm_a.ptr as *const f32, gdn.ssm_dt.ptr as *const f32, gdn.ssm_norm.ptr as *const f32, s_st, (self.attn_out.ptr as *mut f32).add(off * v_dim), nk_arg, gdn.n_v_heads as i32, gdn.head_dim as i32, ku as i32, gdn_eps);
                            }
                        }
                    }
                    let wo_in = if gdn.rot_o {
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
                    #[cfg(target_os = "macos")]
                    if b >= 512 && hc_bf16_on && self.tp_world <= 1 && self.hc.as_ref().map(|h| h.layers[li].attn.fused_inject).unwrap_or(false) {
                        unsafe { ops_ext::rad_mtl_expect_f16_out(self.proj_out.ptr); }
                    }
                    gdn.wo.matmul(s, wo_in, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                }
                StdAttn::Gqa(gqa) => {
                    let q_proj_dst = if gqa.q_has_gate { self.q_full_buf.ptr as *mut f32 } else { self.q_buf.ptr as *mut f32 };
                    #[cfg(target_os = "macos")]
                    if b >= 512 && gqa.q_has_gate {
                        unsafe { ops_ext::rad_mtl_expect_f16_out(q_proj_dst as *const core::ffi::c_void); }
                    }
                    gqa.wq.matmul_prequant(s, self.xq_buf.ptr, attn_x_ptr, q_proj_dst, b)?;
                    gqa.wk.matmul_prequant(s, self.xq_buf.ptr, attn_x_ptr, self.k_buf.ptr as *mut f32, b)?;
                    gqa.wv.matmul_prequant(s, self.xq_buf.ptr, attn_x_ptr, self.v_buf.ptr as *mut f32, b)?;
                    if gqa.q_has_gate {
                        unsafe { ops_ext::rad_llm_q_gate_split(s, self.q_full_buf.ptr as *const f32, self.q_buf.ptr as *mut f32, self.head_gate_buf.ptr as *mut f32, self.cfg.n_head as i32, self.cfg.head_dim as i32, b as i32); }
                    } else if let Some(ref ag) = gqa.attn_gate {
                        ag.matmul_prequant(s, self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.head_gate_buf.ptr as *mut f32, b)?;
                    }
                    let qn_ptr = layer.q_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                    let kn_ptr = layer.k_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                    let qsa_layer_ok = layer_swa == 0 && self.qsa.as_ref().map(|q| q.has_layer(li, kv_idx)).unwrap_or(false);
                    if qsa_layer_ok {
                        self.qsa.as_ref().unwrap().run_multi_proj(s, li, self.xq_buf.ptr, attn_x_ptr, b, false)?;
                    }
                    let mut kv_pf_batched = false;
                    if !use_tq && n_users >= 2 && n_users <= 256 && self.cfg.head_dim <= 256 {
                        let mut kc_ptrs = vec![std::ptr::null_mut::<u16>(); n_users];
                        let mut vc_ptrs = vec![std::ptr::null_mut::<u16>(); n_users];
                        let mut offs_i = vec![0i32; n_users];
                        let mut lens_i = vec![0i32; n_users];
                        let caps_i: Vec<i32> = seqs.iter().map(|&sq| self.slot_max_ctx(sq) as i32).collect();
                        let mut max_ku = 0usize;
                        for u in 0..n_users {
                            let (kc, vc) = self.slot_kv_ptrs(seqs[u], kv_idx);
                            kc_ptrs[u] = kc as *mut u16;
                            vc_ptrs[u] = vc as *mut u16;
                            offs_i[u] = offsets[u] as i32;
                            lens_i[u] = lengths[u] as i32;
                            max_ku = max_ku.max(lengths[u]);
                        }
                        if max_ku > 0 {
                            kv_pf_batched = unsafe {
                                ops_ext::rad_llm_qk_norm_rope_kv_multi(
                                    s,
                                    self.q_buf.ptr as *mut f32,
                                    self.k_buf.ptr as *mut f32,
                                    self.v_buf.ptr as *const f32,
                                    qn_ptr,
                                    kn_ptr,
                                    kc_ptrs.as_ptr(),
                                    vc_ptrs.as_ptr(),
                                    offs_i.as_ptr(),
                                    lens_i.as_ptr(),
                                    caps_i.as_ptr(),
                                    self.d_pos.ptr as *const i32,
                                    self.d_kv_pos.ptr as *const i32,
                                    n_users as i32,
                                    max_ku as i32,
                                    self.cfg.n_head as i32,
                                    self.cfg.n_head_kv as i32,
                                    self.cfg.head_dim as i32,
                                    layer_rope_dim,
                                    layer_theta,
                                    self.cfg.rms_eps,
                                    layer_neox,
                                    self.cfg.norm_weight_offset,
                                    1,
                                ) == 0
                            };
                        }
                    }
                    let mut qsa_pf_batched = false;
                    if qsa_layer_ok && n_users >= 2 && n_users <= 256 {
                        let mut kr_ptrs = vec![std::ptr::null_mut::<u16>(); n_users];
                        let mut kp_ptrs = vec![std::ptr::null_mut::<u16>(); n_users];
                        let mut offs_i = vec![0i32; n_users];
                        let mut lens_i = vec![0i32; n_users];
                        let mut ok_q = true;
                        for u in 0..n_users {
                            if let Some((kr, kp)) = self.slot_qsa_ptrs(seqs[u], kv_idx) {
                                kr_ptrs[u] = kr;
                                kp_ptrs[u] = kp;
                                offs_i[u] = offsets[u] as i32;
                                lens_i[u] = lengths[u] as i32;
                            } else {
                                ok_q = false;
                                break;
                            }
                        }
                        let qsa_same_ctx = seqs.iter().all(|&sq| self.slot_max_ctx(sq) == self.max_ctx);
                        if ok_q && qsa_same_ctx {
                            qsa_pf_batched = self.qsa.as_ref().unwrap().run_multi_prep_k_dev(
                                s, li, kr_ptrs.as_ptr(), kp_ptrs.as_ptr(), &offs_i, &lens_i,
                                self.d_pos.ptr as *const i32, self.d_kv_pos.ptr as *const i32,
                                n_users as i32, layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset,
                            );
                        }
                    }
                    let mut gqa_pf_batched = false;
                    if cfg!(target_os = "macos") && !use_tq && kv_pf_batched && (!qsa_layer_ok || qsa_pf_batched) && n_users >= 2 && n_users <= 256 && self.cfg.head_dim <= 256 && b < 65535 {
                        let mut kc_ptrs = vec![std::ptr::null::<u16>(); n_users];
                        let mut vc_ptrs = vec![std::ptr::null::<u16>(); n_users];
                        let mut offs_i = vec![0i32; n_users];
                        let mut lens_i = vec![0i32; n_users];
                        let pos0_i = vec![0i32; n_users];
                        let mut max_ku = 0usize;
                        for u in 0..n_users {
                            let (kc, vc) = self.slot_kv_ptrs(seqs[u], kv_idx);
                            kc_ptrs[u] = kc as *const u16;
                            vc_ptrs[u] = vc as *const u16;
                            offs_i[u] = offsets[u] as i32;
                            lens_i[u] = lengths[u] as i32;
                            max_ku = max_ku.max(lengths[u]);
                        }
                        if max_ku > 0 {
                            gqa_pf_batched = unsafe {
                                ops_ext::rad_llm_gqa_tree_dpos_multi(
                                    s,
                                    self.q_buf.ptr as *const f32,
                                    kc_ptrs.as_ptr(),
                                    vc_ptrs.as_ptr(),
                                    offs_i.as_ptr(),
                                    lens_i.as_ptr(),
                                    pos0_i.as_ptr(),
                                    std::ptr::null(),
                                    self.attn_out.ptr as *mut f32,
                                    std::ptr::null(),
                                    n_users as i32,
                                    max_ku as i32,
                                    self.cfg.n_head as i32,
                                    self.cfg.n_head_kv as i32,
                                    self.cfg.head_dim as i32,
                                    layer_swa,
                                    self.cfg.attn_logit_softcap,
                                    2,
                                ) == 0
                            };
                        }
                    }
                    if !gqa_pf_batched {
                    for u in 0..n_users {
                        let off = offsets[u];
                        let ku = lengths[u];
                        let (kc, vc) = self.slot_kv_ptrs(seqs[u], kv_idx);
                        let slot_cap = self.slot_max_ctx(seqs[u]) as i32;
                        if !kv_pf_batched {
                            unsafe {
                                ops_ext::rad_llm_qk_norm_rope_kv(s, (self.q_buf.ptr as *mut f32).add(off * q_stride), (self.k_buf.ptr as *mut f32).add(off * kv_stride), (self.v_buf.ptr as *const f32).add(off * kv_stride), qn_ptr, kn_ptr, kc, vc, (self.d_pos.ptr as *const i32).add(off), (self.d_kv_pos.ptr as *const i32).add(off), ku as i32, self.cfg.n_head as i32, self.cfg.n_head_kv as i32, self.cfg.head_dim as i32, layer_rope_dim, slot_cap, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset, if use_tq { 0 } else { 1 });
                                if use_tq {
                                    ops_ext::rad_llm_tq_store_kv(s, (self.k_buf.ptr as *const f32).add(off * kv_stride), (self.v_buf.ptr as *const f32).add(off * kv_stride), kc as *mut u32, vc as *mut u32, (self.d_kv_pos.ptr as *const i32).add(off), ku as i32, self.cfg.n_head_kv as i32, self.cfg.head_dim as i32, self.kv_tq_bits);
                                }
                            }
                        }
                        if qsa_layer_ok && !qsa_pf_batched {
                            if let Some((kr, kp)) = self.slot_qsa_ptrs(seqs[u], kv_idx) {
                                let _ = self.qsa.as_ref().unwrap().run_multi_slot_select_slice(s, li, kr, kp, slot_cap as usize, off, ku, self.d_pos.ptr as *const i32, self.d_kv_pos.ptr as *const i32, std::ptr::null(), 0, layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset, false);
                            }
                        }
                        unsafe {
                            if use_tq {
                                ops_ext::rad_llm_gqa_batch_tq(s, (self.q_buf.ptr as *const f32).add(off * q_stride), kc as *const u32, vc as *const u32, std::ptr::null(), (self.attn_out.ptr as *mut f32).add(off * q_stride), 0, ku as i32, self.cfg.n_head as i32, self.cfg.n_head_kv as i32, self.cfg.head_dim as i32, layer_swa, self.cfg.attn_logit_softcap, self.kv_tq_bits, 0);
                            } else {
                                ops_ext::rad_llm_gqa_prefill(s, (self.q_buf.ptr as *const f32).add(off * q_stride), kc as *const u16, vc as *const u16, self.d_mask.ptr as *const i32, (self.attn_out.ptr as *mut f32).add(off * q_stride), 0, ku as i32, self.cfg.n_head as i32, self.cfg.n_head_kv as i32, self.cfg.head_dim as i32, slot_cap, layer_swa, self.cfg.attn_logit_softcap, 0);
                            }
                        }
                    }
                    }
                    if gqa.q_has_gate {
                        unsafe { ops_ext::rad_llm_elem_gate_mul(s, self.attn_out.ptr as *mut f32, self.head_gate_buf.ptr as *const f32, q_stride as i32, b as i32); }
                    } else if let Some(ref ag) = gqa.attn_gate {
                        if ag.n_out == q_stride {
                            unsafe { ops_ext::rad_llm_elem_gate_mul(s, self.attn_out.ptr as *mut f32, self.head_gate_buf.ptr as *const f32, q_stride as i32, b as i32); }
                        } else {
                            unsafe { ops_ext::rad_llm_head_gate_mul(s, self.attn_out.ptr as *mut f32, self.head_gate_buf.ptr as *const f32, self.xq_buf.ptr, self.cfg.n_head as i32, self.cfg.head_dim as i32, b as i32, 0); }
                        }
                    }
                    let wo_in = if gqa.rot_o {
                        if let Some(ref h) = self.hadamard {
                            unsafe { ops_ext::rad_llm_fwht(s, self.attn_out.ptr as *const f32, h.signs_ptr(gqa.wo.n_in), self.rot_buf.ptr as *mut f32, gqa.wo.n_in as i32, b as i32, h.block_size as i32, h.fwd_mode(), 0, 0, 0); }
                            self.rot_buf.ptr as *const f32
                        } else {
                            self.attn_out.ptr as *const f32
                        }
                    } else {
                        self.attn_out.ptr as *const f32
                    };
                    #[cfg(target_os = "macos")]
                    if b >= 512 && hc_bf16_on && self.tp_world <= 1 && self.hc.as_ref().map(|h| h.layers[li].attn.fused_inject).unwrap_or(false) {
                        unsafe { ops_ext::rad_mtl_expect_f16_out(self.proj_out.ptr); }
                    }
                    gqa.wo.matmul(s, wo_in, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                }
                _ => anyhow::bail!("unsupported attn in prefill_multi_seqs"),
            }
            let pan_ptr = layer.post_attn_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
            let ffn_rot_in = matches!(&layer.ffn, StdFfn::Dense(mlp) if mlp.rot_in);
            let mut ffn_q8_ready = false;
            if self.tp_world > 1 { self.maybe_tp_allreduce(s, self.proj_out.ptr as *mut f32, b * n_embd, (global_li * 2) as u32)?; }
            if let Some(ref hc) = self.hc {
                #[cfg(target_os = "macos")]
                if hc_bf16_on && b >= 512 && !ffn_rot_in && self.tp_world <= 1 && matches!(&layer.ffn, StdFfn::MoeStacked(m) if m.ssd_stream.is_none()) && li + 1 < self.layers.len() && self.ple.as_ref().map_or(true, |p| p.layer_slot_idx(global_li + 1).is_none()) {
                    unsafe { ops_ext::rad_mtl_expect_f16_out(self.norm_buf.ptr); }
                }
                ffn_q8_ready = hc.post_attn_pre_ffn(s, li, &self.proj_out, &self.norm_buf, self.xq_buf.ptr, b, self.cfg.rms_eps, self.cfg.norm_weight_offset, matches!(layer.ffn, StdFfn::MoeStacked(_)) || !ffn_rot_in)?;
            } else {
                unsafe { ops_ext::rad_llm_post_res_rmsnorm_q8(s, self.cur.ptr as *mut f32, self.proj_out.ptr as *const f32, pan_ptr, layer.ffn_norm.ptr as *const f32, self.norm_buf.ptr as *mut f32, self.xq_buf.ptr, n_embd_i, b as i32, self.cfg.rms_eps, self.cfg.norm_weight_offset, self.post_norm_flag()); }
            }
            let mut hc_post_ffn_done = false;
            match &layer.ffn {
                StdFfn::Dense(mlp) => {
                    let ffn_x_ptr = if mlp.rot_in {
                        if let Some(ref h) = self.hadamard {
                            unsafe { ops_ext::rad_llm_fwht(s, self.norm_buf.ptr as *const f32, h.signs_ptr(n_embd), self.rot_buf.ptr as *mut f32, n_embd_i, b as i32, h.block_size as i32, h.fwd_mode(), 0, 0, 0); }
                            self.rot_buf.ptr as *const f32
                        } else {
                            self.norm_buf.ptr as *const f32
                        }
                    } else {
                        self.norm_buf.ptr as *const f32
                    };
                    if (!ffn_q8_ready || mlp.rot_in) && matches!(mlp.w_gate.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) {
                        unsafe { ops::rad_quantize_q8_1(s, ffn_x_ptr, self.xq_buf.ptr, n_embd_i, b as i32); }
                    }
                    Self::run_dense_mlp_on(s, mlp, self.hadamard.as_ref(), self.xq_buf.ptr, ffn_x_ptr, self.rot_buf.ptr as *mut f32, self.gate_buf.ptr as *mut f32, self.up_buf.ptr as *mut f32, self.act_buf.ptr as *mut f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b, act_i)?;
                }
                StdFfn::MoeStacked(moe) => {
                    let sc = self.stacked_moe_scratch.as_ref().ok_or_else(|| anyhow::anyhow!("missing stacked moe scratch"))?;
                    let dst_routed = if moe.shared.is_some() { &self.moe_accum } else { &self.proj_out };
                    let defer_moe_red = b >= 2
                        && moe.shared.is_some()
                        && moe.shared_gate.is_some()
                        && self.tp_world <= 1
                        && (n_embd & 3) == 0
                        && self.hc.as_ref().map_or(false, |h| h.hc_mult <= 4 && h.layers[li].ffn.fused_inject);
                    if defer_moe_red {
                        unsafe { ops_ext::rad_llm_moe_defer_reduce(self.moe_accum.ptr as *const f32, 1); }
                    }
                    q4hc::run_stacked_moe_routed(s, moe, sc, &self.cfg, &self.norm_buf, &self.xq_buf, &self.router_logits, dst_routed, b, act_i, ffn_q8_ready)?;
                    if defer_moe_red {
                        unsafe { ops_ext::rad_llm_moe_defer_reduce(std::ptr::null(), 0); }
                    }
                    if let Some(ref sh) = moe.shared {
                        let can_fuse_next = li + 1 < self.layers.len() && self.ple.as_ref().map_or(true, |p| p.layer_slot_idx(global_li + 1).is_none());
                        #[cfg(target_os = "macos")]
                        if b >= 512 && hc_bf16_on && self.tp_world <= 1 && can_fuse_next && moe.shared_gate.is_some() && self.hc.is_some() && sh.w_down.bias.is_none() && (n_embd >> 2) <= 512 {
                            unsafe { ops_ext::rad_mtl_expect_f16_out(self.proj_out.ptr); }
                        }
                        Self::run_dense_mlp_on(s, sh, self.hadamard.as_ref(), self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.rot_buf.ptr as *mut f32, self.gate_buf.ptr as *mut f32, self.up_buf.ptr as *mut f32, self.act_buf.ptr as *mut f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b, act_i)?;
                        if let (Some(ref sg), Some(ref hc)) = (&moe.shared_gate, &self.hc) {
                            if self.tp_world <= 1 {
                                if can_fuse_next && hc.try_post_ffn_shared_moe_next_norm(s, li, &self.norm_buf, sg, &self.proj_out, &self.moe_accum, self.xq_buf.ptr, b, self.cfg.rms_eps) { hc_post_ffn_done = true; hc_next_norm_done = true; }
                                else if hc.try_post_ffn_shared_moe(s, li, &self.norm_buf, sg, &self.proj_out, &self.moe_accum, b) { hc_post_ffn_done = true; }
                            }
                        }
                        if !hc_post_ffn_done {
                            if let Some(ref sg) = moe.shared_gate {
                                q4hc::apply_shared_expert_gate_dev(s, &self.norm_buf, sg, &self.proj_out, n_embd, b)?;
                            }
                            unsafe { ops_ext::rad_llm_res_add_batch(s, self.proj_out.ptr as *mut f32, self.moe_accum.ptr as *const f32, n_embd_i, b as i32); }
                        }
                    }
                }
                _ => anyhow::bail!("unsupported ffn in prefill_multi_seqs"),
            }
            if !hc_post_ffn_done && self.tp_world > 1 { self.maybe_tp_allreduce(s, self.proj_out.ptr as *mut f32, b * n_embd, (global_li * 2 + 1) as u32)?; }
            if let Some(ref hc) = self.hc {
                if !hc_post_ffn_done {
                    hc.post_sublayer(s, li, true, &self.proj_out, b)?;
                }
                if !d_cap_ptr.is_null() && !use_block_input_tap {
                    if let Some(ci) = target_layer_ids.iter().position(|&lid| lid == li) {
                        hc.mean_collapse_to(s, unsafe { d_cap_ptr.add(ci * b * n_embd) }, b);
                    }
                }
            } else {
                let cap_ci = if !d_cap_ptr.is_null() { target_layer_ids.iter().position(|&lid| lid == li) } else { None };
                if cap_ci.is_none() && li + 1 < self.layers.len() {
                    has_pending_res = true;
                    pending_post_ffn = layer.post_ffn_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                } else {
                    if let Some(ref pfn) = layer.post_ffn_norm {
                        unsafe { ops_ext::rad_llm_rmsnorm(s, self.proj_out.ptr as *const f32, pfn.ptr as *const f32, self.proj_out.ptr as *mut f32, n_embd_i, b as i32, self.cfg.post_norm_eps, self.cfg.norm_weight_offset); }
                    }
                    unsafe { ops_ext::rad_llm_res_add_batch(s, self.cur.ptr as *mut f32, self.proj_out.ptr as *const f32, n_embd_i, b as i32); }
                    if let Some(ci) = cap_ci {
                        unsafe {
                            let dst = d_cap_ptr.add(ci * b * n_embd) as *mut core::ffi::c_void;
                            rad_hip::hipMemcpyAsync(dst, self.cur.ptr, b * n_embd * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                        }
                    }
                }
            }
        }
        if !self.has_lm_head {
            unsafe { rad_hip::hipStreamSynchronize(s); }
            for u in 0..n_users { if seqs[u] == 0 { self.pos = lengths[u]; } else if let Some(ref mut m) = self.multi { m.extra[seqs[u] - 1].pos = lengths[u]; } }
            return Ok(vec![0i32; n_users]);
        }
        let skip_out_norm = self.hc.as_ref().map(|h| h.out_norm.is_some()).unwrap_or(false);
        if let Some(ref hc) = self.hc {
            hc.sync_prefill_bf16(s, b, self.layers.len(), self.layers.len(), false, &mut hc_bf16_on);
            let _ = hc.collapse_to_out(s, &self.cur, self.xq_buf.ptr, b, self.cfg.rms_eps, self.cfg.norm_weight_offset, false)?;
        }
        let mut last_gathered = false;
        if n_users > 0 && (n_embd & 3) == 0 {
            let last_idx: Vec<i32> = (0..n_users).map(|u| (offsets[u] + lengths[u] - 1) as i32).collect();
            let mut ok_g = true;
            let mut off = 0usize;
            while off < n_users {
                let take = (n_users - off).min(64);
                let rc = unsafe {
                    ops_ext::rad_llm_cap_gather_f32(
                        s,
                        self.cur.ptr as *const f32,
                        (self.proj_out.ptr as *mut f32).add(off * n_embd),
                        last_idx.as_ptr().add(off),
                        b as i32,
                        n_embd as i32,
                        1,
                        take as i32,
                    )
                };
                if rc != 0 {
                    ok_g = false;
                    break;
                }
                off += take;
            }
            last_gathered = ok_g;
        }
        if !last_gathered {
            for u in 0..n_users {
                let src_idx = offsets[u] + lengths[u] - 1;
                unsafe { rad_hip::hipMemcpyAsync((self.proj_out.ptr as *mut f32).add(u * n_embd) as *mut core::ffi::c_void, (self.cur.ptr as *const f32).add(src_idx * n_embd) as *const core::ffi::c_void, n_embd * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s); }
            }
        }
        let base_head_ptr = if skip_out_norm { self.proj_out.ptr as *const f32 } else {
            unsafe { ops_ext::rad_llm_rmsnorm(s, self.proj_out.ptr as *const f32, self.out_norm.ptr as *const f32, self.norm_buf.ptr as *mut f32, n_embd_i, n_users as i32, self.cfg.rms_eps, self.cfg.norm_weight_offset); }
            self.norm_buf.ptr as *const f32
        };
        let head_x_ptr = if self.rot_lm_head {
            if let Some(ref h) = self.hadamard {
                unsafe { ops_ext::rad_llm_fwht(s, base_head_ptr, h.signs_ptr(n_embd), self.rot_buf.ptr as *mut f32, n_embd_i, n_users as i32, h.block_size as i32, h.fwd_mode(), 0, 0, 0); }
                self.rot_buf.ptr as *const f32
            } else {
                base_head_ptr
            }
        } else {
            base_head_ptr
        };
        let (logits_ptr, args_ptr) = {
            let m = self.multi.as_mut().ok_or_else(|| anyhow::anyhow!("multi not enabled"))?;
            m.last_b = n_users;
            m.logits_screened = false;
            m.logits_from_proj_out = true;
            (m.logits_multi.ptr as *mut f32, m.d_args_multi.ptr as *mut i32)
        };
        let mut screened_ok = false;
        if self.can_screen_lm_head(n_users) {
            if let (Some(ref head), Some(w_fmt)) = (&self.lm_head, self.lm_head_screen_fmt()) {
                let xq_p = if cfg!(target_os = "macos") {
                    std::ptr::null()
                } else {
                    unsafe { ops::rad_quantize_q8_1(s, head_x_ptr, self.xq_buf.ptr, n_embd_i, n_users as i32); }
                    self.xq_buf.ptr as *const core::ffi::c_void
                };
                let rc = unsafe { ops_ext::rad_llm_lm_head_screen_sample(s, head.w.ptr as *const u8, w_fmt, xq_p, head_x_ptr, self.cfg.vocab_size as i32, n_embd_i, n_users as i32, 0, 0, self.cfg.final_logit_softcap, 0.0, 0, 1.0, 0.0, 0, args_ptr, std::ptr::null_mut()) };
                if rc == 0 {
                    screened_ok = true;
                }
            }
        }
        if !screened_ok {
            if let Some(ref head) = self.lm_head {
                head.matmul(s, head_x_ptr, self.xq_buf.ptr, logits_ptr, n_users)?;
            } else {
                unsafe {
                    ops::rad_quantize_q8_1(s, head_x_ptr, self.xq_buf.ptr, n_embd_i, n_users as i32);
                    ops::rad_gemm_q8_0_sudot4(s, self.tok_embd.ptr as *const u8, self.xq_buf.ptr, logits_ptr, self.cfg.vocab_size as i32, n_embd_i, n_users as i32);
                }
            }
            unsafe { ops::rad_softcap_argmax_batch(s, logits_ptr, self.cfg.final_logit_softcap, self.cfg.vocab_size as i32, self.cfg.vocab_size as i32, args_ptr, n_users as i32); }
        } else if let Some(ref mut m) = self.multi {
            m.logits_screened = true;
        }
        unsafe { rad_hip::hipStreamSynchronize(s); }
        let mut out_toks = vec![0i32; n_users];
        let raw = unsafe { std::slice::from_raw_parts_mut(out_toks.as_mut_ptr() as *mut u8, n_users * 4) };
        let rc = unsafe { rad_hip::hipMemcpy(raw.as_mut_ptr() as *mut core::ffi::c_void, args_ptr as *const core::ffi::c_void, n_users * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST) };
        if rc != rad_hip::HIP_SUCCESS {
            anyhow::bail!("hipMemcpy d_args_multi failed rc={rc}");
        }
        for u in 0..n_users {
            let sq = seqs[u];
            if sq == 0 {
                self.pos = lengths[u];
            } else if let Some(ref mut m) = self.multi {
                m.extra[sq - 1].pos = lengths[u];
            }
        }
        if let Some(dr) = dr_opt {
            let inj_lim = dr.inj_chunk().max(256);
            let mut done = vec![0usize; n_users];
            loop {
                let mut b_seqs = Vec::with_capacity(n_users);
                let mut b_offs = Vec::with_capacity(n_users);
                let mut b_lens = Vec::with_capacity(n_users);
                let mut b_pos0 = Vec::with_capacity(n_users);
                let mut tot = 0usize;
                for u in 0..n_users {
                    let rem = lengths[u].saturating_sub(done[u]);
                    if rem == 0 {
                        continue;
                    }
                    let space = inj_lim.saturating_sub(tot);
                    if space == 0 {
                        break;
                    }
                    let take = rem.min(space);
                    b_seqs.push(seqs[u]);
                    b_offs.push(offsets[u] + done[u]);
                    b_lens.push(take);
                    b_pos0.push(done[u]);
                    done[u] += take;
                    tot += take;
                }
                if tot == 0 {
                    break;
                }
                dr.inject_accepted_multi_dev(self, &b_seqs, &b_offs, &b_lens, &b_pos0)?;
            }
            unsafe { rad_hip::hipStreamSynchronize(s); }
        } else if let Some(ds) = ds_opt {
            if ds.has_tap_ring() {
                let inj_lim = ds.ring_inj_cap_toks().max(64);
                let mut done = vec![0usize; n_users];
                loop {
                    let mut b_seqs = Vec::with_capacity(n_users);
                    let mut b_offs = Vec::with_capacity(n_users);
                    let mut b_lens = Vec::with_capacity(n_users);
                    let mut b_pos0 = Vec::with_capacity(n_users);
                    let mut tot = 0usize;
                    for u in 0..n_users {
                        let rem = lengths[u].saturating_sub(done[u]);
                        if rem == 0 {
                            continue;
                        }
                        let space = inj_lim.saturating_sub(tot);
                        if space == 0 {
                            break;
                        }
                        let take = rem.min(space);
                        b_seqs.push(seqs[u]);
                        b_offs.push(offsets[u] + done[u]);
                        b_lens.push(take);
                        b_pos0.push(done[u]);
                        done[u] += take;
                        tot += take;
                    }
                    if tot == 0 {
                        break;
                    }
                    ds.inject_ring_accepted_multi_dev(self, &b_seqs, &b_offs, &b_lens, &b_pos0)?;
                }
            }
        }
        Ok(out_toks)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mixed_verify_and_prefill(
        &mut self,
        dec_seqs: &[usize],
        dec_chains: &[Vec<i32>],
        dec_sample_cfgs: &[Option<(f32, i32, f32, f32, u64)>],
        pf_seqs: &[usize],
        pf_prompts: &[&[i32]],
        pf_sample_cfgs: &[Option<(f32, i32, f32, f32, u64)>],
        mut dr_opt: Option<&mut UBTreeDrafter>,
    ) -> Result<(Vec<Vec<i32>>, Vec<i32>)> {
        if self.tt_qwen4.is_some() || self.tt_muse().is_some() {
            anyhow::bail!("mixed_verify_and_prefill unsupported on tt_qwen4/tt_muse");
        }
        let _bf16_guard = Bf16SuppressGuard::enter();
        let n_dec = dec_seqs.len();
        let n_pf = pf_seqs.len();
        if n_pf == 0 || n_dec != dec_chains.len() || n_dec != dec_sample_cfgs.len() || n_pf != pf_prompts.len() || n_pf != pf_sample_cfgs.len() || !self.supports_multi_spec() {
            anyhow::bail!("invalid mixed_verify_and_prefill args");
        }
        let can_roll_mix = n_dec > 0
            && n_dec <= 256
            && self.layers.iter().all(|l| match &l.attn {
                StdAttn::Gdn(g) => g.head_dim == 128 && g.d_conv == 4,
                _ => true,
            })
            && self.tree_state.as_ref().map(|st| {
                !st.gdn_saved_alt.is_empty()
                    && st.gdn_pending.as_ref().map(|p| {
                        p.bank == (st.gdn_cur_bank ^ 1)
                            && p.path.is_none()
                            && p.seqs.iter().all(|sq| dec_seqs.contains(sq) || pf_seqs.contains(sq))
                    }).unwrap_or(false)
            }).unwrap_or(false);
        let rolled_pending = if can_roll_mix {
            self.tree_state.as_mut().and_then(|st| st.gdn_pending.take())
        } else {
            self.flush_pending_multi_gdn_commit();
            None
        };
        let max_s = self.multi.as_ref().map(|m| m.max_seqs).unwrap_or(1);
        let n_total = n_dec + n_pf;
        let mut seqs = Vec::with_capacity(n_total);
        let mut offsets = Vec::with_capacity(n_total);
        let mut lengths = Vec::with_capacity(n_total);
        let mut pos0s = Vec::with_capacity(n_total);
        let mut toks_flat = Vec::new();
        let mut pos_flat = Vec::new();
        let mut max_dec_k = 0usize;
        for u in 0..n_dec {
            let sq = dec_seqs[u];
            let ch = &dec_chains[u];
            if sq >= max_s || ch.is_empty() || ch.len() > 64 {
                anyhow::bail!("invalid dec seq/chain in mixed_verify_and_prefill");
            }
            self.mark_slot_dirty(sq);
            let p0 = self.seq_pos(sq);
            if p0 + ch.len() >= self.slot_max_ctx(sq) {
                anyhow::bail!("dec ctx overflow in mixed_verify_and_prefill");
            }
            seqs.push(sq);
            offsets.push(toks_flat.len());
            lengths.push(ch.len());
            pos0s.push(p0);
            max_dec_k = max_dec_k.max(ch.len());
            for (j, &tk) in ch.iter().enumerate() {
                toks_flat.push(tk);
                pos_flat.push((p0 + j) as i32);
            }
        }
        let b_dec = toks_flat.len();
        for u in 0..n_pf {
            let sq = pf_seqs[u];
            let pr = pf_prompts[u];
            if sq >= max_s || pr.is_empty() || pr.len() >= self.slot_max_ctx(sq) {
                anyhow::bail!("invalid pf seq/prompt in mixed_verify_and_prefill");
            }
            self.mark_slot_dirty(sq);
            self.reset_seq(sq);
            if let Some(ref mut dr) = dr_opt {
                dr.reset_seq(sq);
            }
            seqs.push(sq);
            offsets.push(toks_flat.len());
            lengths.push(pr.len());
            pos0s.push(0);
            for (j, &tk) in pr.iter().enumerate() {
                toks_flat.push(tk);
                pos_flat.push(j as i32);
            }
        }
        let b = toks_flat.len();
        let out_n = b_dec + n_pf;
        if b > self.max_batch || out_n > 64 {
            anyhow::bail!("mixed_verify_and_prefill b={b} out_n={out_n} exceeds limits");
        }
        let s = self.stream;
        let n_embd = self.cfg.n_embd;
        let n_embd_i = n_embd as i32;
        self.ensure_tree_state(out_n.max(64))?;
        let target_layer_ids: Vec<usize> = dr_opt.as_ref().map(|dr| dr.target_layer_ids.clone()).unwrap_or_default();
        let mut d_cap_ptr: *mut f32 = std::ptr::null_mut();
        let d_parent_ptr: *const i32;
        let cur_bank: usize;
        {
            let st = self.tree_state.as_mut().unwrap();
            if !target_layer_ids.is_empty() {
                let n_cap = target_layer_ids.len();
                let need_bytes = n_cap * b * n_embd * 4;
                let need_cap = st.d_cap_feats.as_ref().map(|buf| buf.len < need_bytes).unwrap_or(true) || st.cap_n_layers < n_cap;
                if need_cap {
                    let cap_b_alloc = self.max_batch.min(2048).max(b).max(64);
                    st.d_cap_feats = Some(dev_alloc(n_cap * cap_b_alloc * n_embd * 4)?);
                    st.cap_n_layers = n_cap;
                    st.verify_graphs.clear();
                    st.verify_graph_warmed.clear();
                    st.commit_graphs.clear();
                    st.multi_verify_graphs.clear();
                    st.multi_verify_warmed.clear();
                }
                st.cap_b = b;
                d_cap_ptr = st.d_cap_feats.as_ref().unwrap().ptr as *mut f32;
            }
            if st.chain_meta_len < max_dec_k {
                let meta_n = max_dec_k.max(16).min(st.max_nodes);
                let chain_parents: Vec<i32> = (0..meta_n).map(|i| i as i32 - 1).collect();
                let chain_anc: Vec<u64> = (0..meta_n).map(|i| if i == 63 { u64::MAX } else { (1u64 << (i + 1)) - 1 }).collect();
                let chain_path: Vec<i32> = (0..meta_n).map(|i| i as i32).collect();
                let parb = unsafe { std::slice::from_raw_parts(chain_parents.as_ptr() as *const u8, meta_n * 4) };
                let ancb = unsafe { std::slice::from_raw_parts(chain_anc.as_ptr() as *const u8, meta_n * 8) };
                let pathb = unsafe { std::slice::from_raw_parts(chain_path.as_ptr() as *const u8, meta_n * 4) };
                dev_copy_from(&mut st.d_parent, parb, Some(s))?;
                dev_copy_from(&mut st.d_anc, ancb, Some(s))?;
                dev_copy_from(&mut st.d_path, pathb, Some(s))?;
                st.chain_meta_len = meta_n;
            }
            d_parent_ptr = st.d_parent.ptr as *const i32;
            cur_bank = st.gdn_cur_bank;
            if let Some(ref p) = rolled_pending {
                let mut p_offs = vec![0i32; n_dec.max(16)];
                let mut p_accs = vec![0i32; n_dec.max(16)];
                for u in 0..n_dec {
                    if let Some(pi) = p.seqs.iter().position(|&sq| sq == dec_seqs[u]) {
                        p_offs[u] = p.offsets[pi] as i32;
                        p_accs[u] = p.acc_lens[pi] as i32;
                    }
                }
                let nb = p_offs.len() * 4;
                let ob = unsafe { std::slice::from_raw_parts(p_offs.as_ptr() as *const u8, nb) };
                let ab = unsafe { std::slice::from_raw_parts(p_accs.as_ptr() as *const u8, nb) };
                dev_copy_from(&mut st.d_prev_offs, ob, Some(s))?;
                dev_copy_from(&mut st.d_prev_accs, ab, Some(s))?;
            }
        }
        let use_roll_mix = rolled_pending.is_some();
        let use_block_input_tap = self.use_hc_block_input_tap();
        let tb = unsafe { std::slice::from_raw_parts(toks_flat.as_ptr() as *const u8, b * 4) };
        let pb = unsafe { std::slice::from_raw_parts(pos_flat.as_ptr() as *const u8, b * 4) };
        dev_copy_from(&mut self.d_toks, tb, Some(s))?;
        dev_copy_from(&mut self.d_pos, pb, Some(s))?;
        dev_copy_from(&mut self.d_kv_pos, pb, Some(s))?;
        if let Some(ref mut ple) = self.ple {
            if ple.ensure_tree_bufs(b_dec.max(1))? {
                if let Some(st) = self.tree_state.as_mut() {
                    st.verify_graphs.clear();
                    st.verify_graph_warmed.clear();
                    st.commit_graphs.clear();
                    st.multi_verify_graphs.clear();
                    st.multi_verify_warmed.clear();
                }
            }
            for u in 0..n_dec {
                let sq = dec_seqs[u];
                if sq == 0 {
                    ple.fill_multi_chain_slot(offsets[u], &dec_chains[u], None);
                } else if let Some(ref m) = self.multi {
                    ple.fill_multi_chain_slot(offsets[u], &dec_chains[u], Some(&m.extra[sq - 1].ple_prev_tokens));
                }
            }
            for u in 0..n_pf {
                let sq = pf_seqs[u];
                let off = offsets[n_dec + u];
                if sq == 0 {
                    ple.fill_multi_chain_slot(off, pf_prompts[u], None);
                    ple.commit_tree_cpu(pf_prompts[u]);
                } else if let Some(ref mut m) = self.multi {
                    ple.fill_multi_chain_slot(off, pf_prompts[u], Some(&m.extra[sq - 1].ple_prev_tokens));
                    crate::arch::ple::PleState::commit_prev_slice(&mut m.extra[sq - 1].ple_prev_tokens, pf_prompts[u]);
                }
            }
            ple.upload_multi_emb(s, b)?;
        }
        self.embed_tokens_into_dev_on(s, self.d_toks.ptr as *const i32, self.cur.ptr as *mut f32, b)?;
        unsafe {
            if self.inv_embd {
                if let Some(ref h) = self.hadamard {
                    ops_ext::rad_llm_fwht(s, self.cur.ptr as *const f32, h.signs_ptr(n_embd), self.cur.ptr as *mut f32, n_embd_i, b as i32, h.block_size as i32, h.inv_mode(), 0, 0, 0);
                }
            }
        }
        if let Some(ref hc) = self.hc {
            hc.init_from_embd(s, &self.cur, b)?;
        }
        let neox = if self.cfg.rope_neox { 1 } else { 0 };
        let act_i = self.cfg.act_kind as i32;
        let q_stride = self.cfg.n_head * self.cfg.head_dim;
        let kv_stride = self.cfg.n_head_kv * self.cfg.head_dim;
        let use_tq = self.kv_tq_bits > 0;
        let mut has_pending_res = false;
        let mut pending_post_ffn: *const f32 = std::ptr::null();
        let mut hc_next_norm_done = false;
        let mut hc_bf16_on = false;
        let allow_hc_bf16 = b >= 64 && self.tp_world <= 1 && self.looped.is_none() && (use_block_input_tap || d_cap_ptr.is_null()) && (2..self.layers.len()).all(|k| self.ple.as_ref().map_or(true, |p| p.layer_slot_idx(self.layer_offset + k).is_none()));
        if let Some(ref hc) = self.hc { hc.clear_prefill_bf16(s); }
        let dec_offs_slice = &offsets[..n_dec];
        let dec_lens_slice = &lengths[..n_dec];
        let pf_offs_slice = &offsets[n_dec..];
        let pf_lens_slice = &lengths[n_dec..];
        for li in 0..self.layers.len() {
            let global_li = self.layer_offset + li;
            if let (Some(ref hc), Some(ref ple)) = (&self.hc, &self.ple) {
                if let Some(pidx) = ple.layer_slot_idx(global_li) {
                    let mut dec_conv: Vec<*mut f32> = Vec::with_capacity(n_dec);
                    for &sq in dec_seqs {
                        let ptr = if sq == 0 { ple.layers[pidx].conv_state.ptr as *mut f32 } else { self.multi.as_ref().unwrap().extra[sq - 1].ple_conv_states[pidx].ptr as *mut f32 };
                        dec_conv.push(ptr);
                    }
                    let mut pf_conv: Vec<*mut f32> = Vec::with_capacity(n_pf);
                    for &sq in pf_seqs {
                        let ptr = if sq == 0 { ple.layers[pidx].conv_state.ptr as *mut f32 } else { self.multi.as_ref().unwrap().extra[sq - 1].ple_conv_states[pidx].ptr as *mut f32 };
                        pf_conv.push(ptr);
                    }
                    ple.apply_multi_mixed(s, global_li, &hc.streams, self.xq_buf.ptr, &dec_conv, dec_offs_slice, dec_lens_slice, b_dec, d_parent_ptr, &pf_conv, pf_offs_slice, pf_lens_slice, b, self.cfg.rms_eps)?;
                }
            }
            let kv_idx = if self.kv.len() == 1 { 0 } else { li };
            let is_swa = self.cfg.layer_is_swa.get(global_li).copied().unwrap_or(false);
            let layer_swa = if is_swa { self.cfg.swa_window as i32 } else { 0 };
            let no_rope = self.cfg.layer_no_rope.get(global_li).copied().unwrap_or(false);
            let layer_rope_dim = if no_rope { 0 } else if !is_swa && self.cfg.rope_full_head_split { self.cfg.rope_dim_full as i32 } else { self.cfg.rope_dim as i32 };
            let layer_neox = if !is_swa && self.cfg.rope_full_head_split { 2 } else { neox };
            let layer_theta = if is_swa { self.cfg.rope_theta_local } else { self.cfg.rope_theta };
            let layer = &self.layers[li];
            let attn_rot_in = match &layer.attn {
                StdAttn::Gqa(gqa) => gqa.rot_in,
                StdAttn::Gdn(gdn) => gdn.rot_in,
                _ => false,
            };
            let attn_needs_q8 = match &layer.attn {
                StdAttn::Gqa(gqa) => matches!(gqa.wq.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) || self.qsa.is_some(),
                StdAttn::Gdn(gdn) => matches!(gdn.wqkv.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0),
                _ => true,
            };
            let delta_ptr = if has_pending_res { self.proj_out.ptr as *const f32 } else { std::ptr::null() };
            let post_ptr = if has_pending_res { pending_post_ffn } else { std::ptr::null() };
            let mut hc_attn_q8_ready = false;
            if let Some(ref hc) = self.hc {
                if hc_next_norm_done {
                    hc_attn_q8_ready = hc.pre_sublayer_from_normed(s, li, false, &self.norm_buf, self.xq_buf.ptr, b, attn_needs_q8 && !attn_rot_in)?;
                    hc_next_norm_done = false;
                } else {
                    hc_attn_q8_ready = hc.pre_sublayer(s, li, false, &self.norm_buf, self.xq_buf.ptr, b, self.cfg.rms_eps, self.cfg.norm_weight_offset, attn_needs_q8 && !attn_rot_in)?;
                }
                hc.sync_prefill_bf16(s, b, li, self.layers.len(), allow_hc_bf16, &mut hc_bf16_on);
                if !d_cap_ptr.is_null() && use_block_input_tap {
                    if let Some(ci) = target_layer_ids.iter().position(|&lid| lid + 1 == li) {
                        unsafe {
                            let dst = d_cap_ptr.add(ci * b * n_embd);
                            if ops_ext::rad_llm_cap_gather_f32(s, self.norm_buf.ptr as *const f32, dst, std::ptr::null(), 1, n_embd_i, -1, b as i32) != 0 {
                                rad_hip::hipMemcpyAsync(dst as *mut core::ffi::c_void, self.norm_buf.ptr, b * n_embd * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                            }
                        }
                    }
                }
            } else {
                unsafe { ops_ext::rad_llm_post_res_rmsnorm_q8(s, self.cur.ptr as *mut f32, delta_ptr, post_ptr, layer.attn_norm.ptr as *const f32, self.norm_buf.ptr as *mut f32, self.xq_buf.ptr, n_embd_i, b as i32, self.cfg.rms_eps, self.cfg.norm_weight_offset, 0); }
            }
            let attn_x_ptr = if attn_rot_in {
                if let Some(ref h) = self.hadamard {
                    unsafe { ops_ext::rad_llm_fwht(s, self.norm_buf.ptr as *const f32, h.signs_ptr(n_embd), self.rot_buf.ptr as *mut f32, n_embd_i, b as i32, h.block_size as i32, h.fwd_mode(), 0, 0, 0); }
                    self.rot_buf.ptr as *const f32
                } else {
                    self.norm_buf.ptr as *const f32
                }
            } else {
                self.norm_buf.ptr as *const f32
            };
            if attn_needs_q8 && !hc_attn_q8_ready {
                unsafe { ops::rad_quantize_q8_1(s, attn_x_ptr, self.xq_buf.ptr, n_embd_i, b as i32); }
            }
            has_pending_res = false;
            pending_post_ffn = std::ptr::null();
            match &layer.attn {
                StdAttn::Gdn(gdn) => {
                    let mut gdn_pair_done = false;
                    if b >= 2 && b <= 128 && matches!(gdn.wqkv.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && gdn.wqkv.fmt == gdn.wgate.fmt && gdn.wqkv.bias.is_none() && gdn.wgate.bias.is_none() {
                        let k_arg = if gdn.wqkv.fmt == LinearFormat::Q8_0 { -(gdn.wqkv.n_in as i32) } else { gdn.wqkv.n_in as i32 };
                        gdn_pair_done = unsafe { ops_ext::rad_llm_pair_q4_b14(s, gdn.wqkv.w.ptr as *const u8, gdn.wgate.w.ptr as *const u8, self.xq_buf.ptr, self.bcx_buf.ptr as *mut f32, self.gdn_z_buf.ptr as *mut f32, gdn.wqkv.n_out as i32, gdn.wgate.n_out as i32, k_arg, b as i32) == 0 };
                    }
                    if !gdn_pair_done {
                        gdn.wqkv.matmul_prequant(s, self.xq_buf.ptr, attn_x_ptr, self.bcx_buf.ptr as *mut f32, b)?;
                        gdn.wgate.matmul_prequant(s, self.xq_buf.ptr, attn_x_ptr, self.gdn_z_buf.ptr as *mut f32, b)?;
                    }
                    let pair_ab = gdn.walpha.fmt == LinearFormat::F32 && gdn.wbeta.fmt == LinearFormat::F32 && gdn.walpha.bias.is_none() && gdn.wbeta.bias.is_none() && (gdn.walpha.n_in & 3) == 0 && b >= 65
                        && unsafe { ops_ext::rad_llm_gemv_f16_pair_b4(s, gdn.walpha.w.ptr as *const f32, gdn.wbeta.w.ptr as *const f32, self.norm_buf.ptr as *const f32, self.gdn_alpha_buf.ptr as *mut f32, self.gdn_beta_buf.ptr as *mut f32, gdn.walpha.n_out as i32, gdn.wbeta.n_out as i32, gdn.walpha.n_in as i32, b as i32) == 0 };
                    if !pair_ab {
                        gdn.walpha.matmul(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, self.gdn_alpha_buf.ptr as *mut f32, b)?;
                        gdn.wbeta.matmul(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, self.gdn_beta_buf.ptr as *mut f32, b)?;
                    }
                    let conv_dim = gdn.n_k_heads * gdn.head_dim * 2 + gdn.n_v_heads * gdn.head_dim;
                    let v_dim = gdn.n_v_heads * gdn.head_dim;
                    let nk_arg = if gdn.v_grouped { -(gdn.n_k_heads as i32) } else { gdn.n_k_heads as i32 };
                    let gdn_eps = if self.cfg.arch_name.contains("qwen4") { -self.cfg.rms_eps } else { self.cfg.rms_eps };
                    if n_dec > 0 {
                        let st_ref = self.tree_state.as_ref().ok_or_else(|| anyhow::anyhow!("missing tree_state"))?;
                        let cur_vec = if cur_bank == 1 && !st_ref.gdn_saved_alt.is_empty() { &st_ref.gdn_saved_alt } else { &st_ref.gdn_saved };
                        let gs_cur = cur_vec.iter().find(|x| x.layer_idx == li).ok_or_else(|| anyhow::anyhow!("missing gdn_saved"))?;
                        unsafe {
                            rad_hip::hipMemcpyAsync(gs_cur.qkv_raw.ptr, self.bcx_buf.ptr, b_dec * conv_dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                            rad_hip::hipMemcpyAsync(gs_cur.alpha.ptr, self.gdn_alpha_buf.ptr, b_dec * gdn.n_v_heads * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                            rad_hip::hipMemcpyAsync(gs_cur.beta.ptr, self.gdn_beta_buf.ptr, b_dec * gdn.n_v_heads * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                        }
                        let mut dec_batched = false;
                        if n_dec <= 256 && gdn.head_dim == 128 && gdn.d_conv == 4 {
                            let mut c_ptrs = vec![std::ptr::null_mut::<f32>(); n_dec];
                            let mut s_ptrs = vec![std::ptr::null_mut::<f32>(); n_dec];
                            let mut offs_i = vec![0i32; n_dec];
                            let mut lens_i = vec![0i32; n_dec];
                            let mut ok_p = true;
                            for u in 0..n_dec {
                                match (self.slot_conv_ptr(dec_seqs[u], li), self.slot_gdn_ssm_ptr(dec_seqs[u], li)) {
                                    (Some(cp), Some(sp)) => { c_ptrs[u] = cp; s_ptrs[u] = sp; offs_i[u] = offsets[u] as i32; lens_i[u] = lengths[u] as i32; }
                                    _ => { ok_p = false; break; }
                                }
                            }
                            if ok_p {
                                if use_roll_mix && !st_ref.gdn_saved_alt.is_empty() {
                                    let prev_vec = if cur_bank == 1 { &st_ref.gdn_saved } else { &st_ref.gdn_saved_alt };
                                    if let Some(gs_prev) = prev_vec.iter().find(|x| x.layer_idx == li) {
                                        dec_batched = unsafe {
                                            ops_ext::rad_llm_gdn_recur_chain_multi_roll(
                                                s,
                                                gs_prev.qkv_raw.ptr as *const f32,
                                                gs_prev.qkv_conv.ptr as *const f32,
                                                gs_prev.alpha.ptr as *const f32,
                                                gs_prev.beta.ptr as *const f32,
                                                st_ref.d_prev_offs.ptr as *const i32,
                                                st_ref.d_prev_accs.ptr as *const i32,
                                                gs_cur.qkv_raw.ptr as *const f32, gdn.conv_w.ptr as *const f32, gs_cur.qkv_conv.ptr as *mut f32,
                                                self.gdn_z_buf.ptr as *const f32, gs_cur.alpha.ptr as *const f32, gs_cur.beta.ptr as *const f32,
                                                gdn.ssm_a.ptr as *const f32, gdn.ssm_dt.ptr as *const f32, gdn.ssm_norm.ptr as *const f32,
                                                c_ptrs.as_ptr(), s_ptrs.as_ptr(), offs_i.as_ptr(), lens_i.as_ptr(),
                                                self.attn_out.ptr as *mut f32, conv_dim as i32, gdn.d_conv as i32,
                                                nk_arg, gdn.n_v_heads as i32, gdn.head_dim as i32, n_dec as i32, gdn_eps,
                                            ) == 0
                                        };
                                    }
                                }
                                if !dec_batched {
                                    dec_batched = unsafe {
                                        ops_ext::rad_llm_gdn_recur_chain_multi(
                                            s, gs_cur.qkv_raw.ptr as *const f32, gdn.conv_w.ptr as *const f32, gs_cur.qkv_conv.ptr as *mut f32,
                                            self.gdn_z_buf.ptr as *const f32, gs_cur.alpha.ptr as *const f32, gs_cur.beta.ptr as *const f32,
                                            gdn.ssm_a.ptr as *const f32, gdn.ssm_dt.ptr as *const f32, gdn.ssm_norm.ptr as *const f32,
                                            c_ptrs.as_ptr(), s_ptrs.as_ptr(), offs_i.as_ptr(), lens_i.as_ptr(),
                                            self.attn_out.ptr as *mut f32, conv_dim as i32, gdn.d_conv as i32,
                                            nk_arg, gdn.n_v_heads as i32, gdn.head_dim as i32, n_dec as i32, gdn_eps,
                                        ) == 0
                                    };
                                }
                            }
                        }
                        if !dec_batched {
                            let tree_ssm_ptr = st_ref.tree_ssm.as_ref().map(|buf| buf.ptr as *mut f32).unwrap_or(std::ptr::null_mut());
                            for u in 0..n_dec {
                                let off = offsets[u];
                                let ku = lengths[u];
                                let c_st = self.slot_conv_ptr(dec_seqs[u], li).ok_or_else(|| anyhow::anyhow!("missing gdn conv"))?;
                                let s_st = self.slot_gdn_ssm_ptr(dec_seqs[u], li).ok_or_else(|| anyhow::anyhow!("missing gdn ssm"))?;
                                unsafe {
                                    ops_ext::rad_llm_gdn_conv_silu_tree(s, (gs_cur.qkv_raw.ptr as *const f32).add(off * conv_dim), gdn.conv_w.ptr as *const f32, c_st as *const f32, d_parent_ptr, (gs_cur.qkv_conv.ptr as *mut f32).add(off * conv_dim), conv_dim as i32, gdn.d_conv as i32, ku as i32);
                                    ops_ext::rad_llm_gdn_recur_tree(s, (gs_cur.qkv_conv.ptr as *const f32).add(off * conv_dim), (self.gdn_z_buf.ptr as *const f32).add(off * v_dim), (gs_cur.alpha.ptr as *const f32).add(off * gdn.n_v_heads), (gs_cur.beta.ptr as *const f32).add(off * gdn.n_v_heads), gdn.ssm_a.ptr as *const f32, gdn.ssm_dt.ptr as *const f32, gdn.ssm_norm.ptr as *const f32, s_st as *const f32, tree_ssm_ptr, d_parent_ptr, (self.attn_out.ptr as *mut f32).add(off * v_dim), nk_arg, gdn.n_v_heads as i32, gdn.head_dim as i32, ku as i32, gdn_eps);
                                }
                            }
                        }
                    }
                    for u in 0..n_pf {
                        let off = offsets[n_dec + u];
                        let ku = lengths[n_dec + u];
                        let c_st = self.slot_conv_ptr(pf_seqs[u], li).ok_or_else(|| anyhow::anyhow!("missing gdn conv"))?;
                        let s_st = self.slot_gdn_ssm_ptr(pf_seqs[u], li).ok_or_else(|| anyhow::anyhow!("missing gdn ssm"))?;
                        unsafe {
                            ops_ext::rad_llm_gdn_conv_silu(s, (self.bcx_buf.ptr as *const f32).add(off * conv_dim), gdn.conv_w.ptr as *const f32, c_st, (self.gdn_qkv_conv_buf.ptr as *mut f32).add(off * conv_dim), conv_dim as i32, gdn.d_conv as i32, ku as i32);
                            ops_ext::rad_llm_gdn_recur_norm_gate(s, (self.gdn_qkv_conv_buf.ptr as *const f32).add(off * conv_dim), (self.gdn_z_buf.ptr as *const f32).add(off * v_dim), (self.gdn_alpha_buf.ptr as *const f32).add(off * gdn.n_v_heads), (self.gdn_beta_buf.ptr as *const f32).add(off * gdn.n_v_heads), gdn.ssm_a.ptr as *const f32, gdn.ssm_dt.ptr as *const f32, gdn.ssm_norm.ptr as *const f32, s_st, (self.attn_out.ptr as *mut f32).add(off * v_dim), nk_arg, gdn.n_v_heads as i32, gdn.head_dim as i32, ku as i32, gdn_eps);
                        }
                    }
                    let wo_in = if gdn.rot_o {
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
                    let mut qkv_done = false;
                    if b >= 2 && b <= 128 && matches!(gqa.wq.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && gqa.wq.fmt == gqa.wk.fmt && gqa.wq.fmt == gqa.wv.fmt && gqa.wq.bias.is_none() && gqa.wk.bias.is_none() && gqa.wv.bias.is_none() {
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
                    } else if let Some(ref ag) = gqa.attn_gate {
                        ag.matmul(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, self.head_gate_buf.ptr as *mut f32, b)?;
                    }
                    let qn_ptr = layer.q_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                    let kn_ptr = layer.k_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                    let qsa_layer_ok = layer_swa == 0 && self.qsa.as_ref().map(|q| q.has_layer(li, kv_idx)).unwrap_or(false);
                    if qsa_layer_ok {
                        self.qsa.as_ref().unwrap().run_multi_proj(s, li, self.xq_buf.ptr, attn_x_ptr, b, false)?;
                    }
                    let mut dec_gqa_batched = false;
                    let max_dec_ku = lengths[..n_dec].iter().copied().max().unwrap_or(0);
                    if use_tq && n_dec >= 1 && n_dec <= 16 && self.cfg.head_dim == 256 && max_dec_ku >= 1 && max_dec_ku <= 16 {
                        let mut kc_u16 = vec![std::ptr::null_mut::<u16>(); n_dec];
                        let mut vc_u16 = vec![std::ptr::null_mut::<u16>(); n_dec];
                        let mut kc_u32 = vec![std::ptr::null_mut::<u32>(); n_dec];
                        let mut vc_u32 = vec![std::ptr::null_mut::<u32>(); n_dec];
                        let mut offs_i = vec![0i32; n_dec];
                        let mut lens_i = vec![0i32; n_dec];
                        let mut caps_i = vec![0i32; n_dec];
                        let mut pos0_i = vec![0i32; n_dec];
                        for u in 0..n_dec {
                            let (kc, vc) = self.slot_kv_ptrs(seqs[u], kv_idx);
                            kc_u16[u] = kc; vc_u16[u] = vc;
                            kc_u32[u] = kc as *mut u32; vc_u32[u] = vc as *mut u32;
                            offs_i[u] = offsets[u] as i32;
                            lens_i[u] = lengths[u] as i32;
                            caps_i[u] = self.slot_max_ctx(seqs[u]) as i32;
                            pos0_i[u] = pos0s[u] as i32;
                        }
                        let st_anc = self.tree_state.as_ref().map(|st| st.d_anc.ptr as *const u64).unwrap_or(std::ptr::null());
                        unsafe {
                            let ok_qk = ops_ext::rad_llm_qk_norm_rope_kv_multi(
                                s, self.q_buf.ptr as *mut f32, self.k_buf.ptr as *mut f32, self.v_buf.ptr as *const f32,
                                qn_ptr, kn_ptr, kc_u16.as_ptr(), vc_u16.as_ptr(),
                                offs_i.as_ptr(), lens_i.as_ptr(), caps_i.as_ptr(),
                                self.d_pos.ptr as *const i32, self.d_kv_pos.ptr as *const i32,
                                n_dec as i32, max_dec_ku as i32, self.cfg.n_head as i32, self.cfg.n_head_kv as i32,
                                self.cfg.head_dim as i32, layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset, 0,
                            ) == 0;
                            let ok_st = ok_qk && ops_ext::rad_llm_tq_store_kv_multi_dev(
                                s, self.k_buf.ptr as *const f32, self.v_buf.ptr as *const f32,
                                kc_u32.as_ptr(), vc_u32.as_ptr(), offs_i.as_ptr(), lens_i.as_ptr(),
                                self.d_kv_pos.ptr as *const i32, n_dec as i32, max_dec_ku as i32,
                                self.cfg.n_head_kv as i32, self.cfg.head_dim as i32, self.kv_tq_bits,
                            ) == 0;
                            let ok_att = ok_st && ops_ext::rad_llm_gqa_batch_tq_dpos_multi(
                                s, self.q_buf.ptr as *const f32,
                                kc_u32.as_ptr() as *const *const u32, vc_u32.as_ptr() as *const *const u32,
                                offs_i.as_ptr(), lens_i.as_ptr(), pos0_i.as_ptr(), st_anc,
                                self.attn_out.ptr as *mut f32, self.d_kv_pos.ptr as *const i32,
                                n_dec as i32, max_dec_ku as i32, self.cfg.n_head as i32, self.cfg.n_head_kv as i32,
                                self.cfg.head_dim as i32, layer_swa, self.cfg.attn_logit_softcap, self.kv_tq_bits, 0,
                            ) == 0;
                            dec_gqa_batched = ok_att;
                        }
                        if dec_gqa_batched && qsa_layer_ok {
                            for u in 0..n_dec {
                                let slot_cap = self.slot_max_ctx(seqs[u]) as usize;
                                if let Some((kr, kp)) = self.slot_qsa_ptrs(seqs[u], kv_idx) {
                                    let _ = self.qsa.as_ref().unwrap().run_multi_slot_select_slice(s, li, kr, kp, slot_cap, offsets[u], lengths[u], self.d_pos.ptr as *const i32, self.d_kv_pos.ptr as *const i32, std::ptr::null(), 0, layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset, false);
                                }
                            }
                        }
                    }
                    let u_start = if dec_gqa_batched { n_dec } else { 0 };
                    for u in u_start..n_total {
                        let off = offsets[u];
                        let ku = lengths[u];
                        let (kc, vc) = self.slot_kv_ptrs(seqs[u], kv_idx);
                        let slot_cap = self.slot_max_ctx(seqs[u]) as i32;
                        unsafe {
                            ops_ext::rad_llm_qk_norm_rope_kv(s, (self.q_buf.ptr as *mut f32).add(off * q_stride), (self.k_buf.ptr as *mut f32).add(off * kv_stride), (self.v_buf.ptr as *const f32).add(off * kv_stride), qn_ptr, kn_ptr, kc, vc, (self.d_pos.ptr as *const i32).add(off), (self.d_kv_pos.ptr as *const i32).add(off), ku as i32, self.cfg.n_head as i32, self.cfg.n_head_kv as i32, self.cfg.head_dim as i32, layer_rope_dim, slot_cap, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset, if use_tq { 0 } else { 1 });
                            if use_tq {
                                ops_ext::rad_llm_tq_store_kv(s, (self.k_buf.ptr as *const f32).add(off * kv_stride), (self.v_buf.ptr as *const f32).add(off * kv_stride), kc as *mut u32, vc as *mut u32, (self.d_kv_pos.ptr as *const i32).add(off), ku as i32, self.cfg.n_head_kv as i32, self.cfg.head_dim as i32, self.kv_tq_bits);
                            }
                        }
                        if qsa_layer_ok {
                            if let Some((kr, kp)) = self.slot_qsa_ptrs(seqs[u], kv_idx) {
                                let _ = self.qsa.as_ref().unwrap().run_multi_slot_select_slice(s, li, kr, kp, slot_cap as usize, off, ku, self.d_pos.ptr as *const i32, self.d_kv_pos.ptr as *const i32, std::ptr::null(), 0, layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset, false);
                            }
                        }
                        unsafe {
                            if use_tq {
                                ops_ext::rad_llm_gqa_batch_tq(s, (self.q_buf.ptr as *const f32).add(off * q_stride), kc as *const u32, vc as *const u32, std::ptr::null(), (self.attn_out.ptr as *mut f32).add(off * q_stride), pos0s[u] as i32, ku as i32, self.cfg.n_head as i32, self.cfg.n_head_kv as i32, self.cfg.head_dim as i32, layer_swa, self.cfg.attn_logit_softcap, self.kv_tq_bits, 0);
                            } else {
                                ops_ext::rad_llm_gqa_prefill(s, (self.q_buf.ptr as *const f32).add(off * q_stride), kc as *const u16, vc as *const u16, self.d_mask.ptr as *const i32, (self.attn_out.ptr as *mut f32).add(off * q_stride), pos0s[u] as i32, ku as i32, self.cfg.n_head as i32, self.cfg.n_head_kv as i32, self.cfg.head_dim as i32, slot_cap, layer_swa, self.cfg.attn_logit_softcap, 0);
                            }
                        }
                    }
                    let mut wo_q8_ready = false;
                    if gqa.q_has_gate {
                        if !cfg!(target_os = "macos") && !gqa.rot_o && matches!(gqa.wo.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && (q_stride & 31) == 0 {
                            unsafe { ops_ext::rad_llm_head_gate_mul(s, self.attn_out.ptr as *mut f32, self.head_gate_buf.ptr as *const f32, self.xq_buf.ptr, self.cfg.n_head as i32, self.cfg.head_dim as i32, b as i32, 2); }
                            wo_q8_ready = true;
                        } else {
                            unsafe { ops_ext::rad_llm_elem_gate_mul(s, self.attn_out.ptr as *mut f32, self.head_gate_buf.ptr as *const f32, q_stride as i32, b as i32); }
                        }
                    } else if gqa.attn_gate.is_some() {
                        unsafe { ops_ext::rad_llm_head_gate_mul(s, self.attn_out.ptr as *mut f32, self.head_gate_buf.ptr as *const f32, self.xq_buf.ptr, self.cfg.n_head as i32, self.cfg.head_dim as i32, b as i32, 0); }
                    }
                    let wo_in = if gqa.rot_o {
                        if let Some(ref h) = self.hadamard {
                            unsafe { ops_ext::rad_llm_fwht(s, self.attn_out.ptr as *const f32, h.signs_ptr(gqa.wo.n_in), self.rot_buf.ptr as *mut f32, gqa.wo.n_in as i32, b as i32, h.block_size as i32, h.fwd_mode(), 0, 0, 0); }
                            self.rot_buf.ptr as *const f32
                        } else {
                            self.attn_out.ptr as *const f32
                        }
                    } else {
                        self.attn_out.ptr as *const f32
                    };
                    if wo_q8_ready {
                        gqa.wo.matmul_prequant(s, self.xq_buf.ptr, wo_in, self.proj_out.ptr as *mut f32, b)?;
                    } else {
                        gqa.wo.matmul(s, wo_in, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                    }
                }
                _ => anyhow::bail!("unsupported attn in mixed_verify_and_prefill"),
            }
            let pan_ptr = layer.post_attn_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
            let ffn_rot_in = matches!(&layer.ffn, StdFfn::Dense(mlp) if mlp.rot_in);
            let mut ffn_q8_ready = false;
            if let Some(ref hc) = self.hc {
                ffn_q8_ready = hc.post_attn_pre_ffn(s, li, &self.proj_out, &self.norm_buf, self.xq_buf.ptr, b, self.cfg.rms_eps, self.cfg.norm_weight_offset, matches!(layer.ffn, StdFfn::MoeStacked(_)) || !ffn_rot_in)?;
            } else {
                unsafe { ops_ext::rad_llm_post_res_rmsnorm_q8(s, self.cur.ptr as *mut f32, self.proj_out.ptr as *const f32, pan_ptr, layer.ffn_norm.ptr as *const f32, self.norm_buf.ptr as *mut f32, self.xq_buf.ptr, n_embd_i, b as i32, self.cfg.rms_eps, self.cfg.norm_weight_offset, 0); }
            }
            let mut hc_post_ffn_done = false;
            match &layer.ffn {
                StdFfn::Dense(mlp) => {
                    let ffn_x_ptr = if mlp.rot_in {
                        if let Some(ref h) = self.hadamard {
                            unsafe { ops_ext::rad_llm_fwht(s, self.norm_buf.ptr as *const f32, h.signs_ptr(n_embd), self.rot_buf.ptr as *mut f32, n_embd_i, b as i32, h.block_size as i32, h.fwd_mode(), 0, 0, 0); }
                            self.rot_buf.ptr as *const f32
                        } else {
                            self.norm_buf.ptr as *const f32
                        }
                    } else {
                        self.norm_buf.ptr as *const f32
                    };
                    if (!ffn_q8_ready || mlp.rot_in) && matches!(mlp.w_gate.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) {
                        unsafe { ops::rad_quantize_q8_1(s, ffn_x_ptr, self.xq_buf.ptr, n_embd_i, b as i32); }
                    }
                    Self::run_dense_mlp_on(s, mlp, self.hadamard.as_ref(), self.xq_buf.ptr, ffn_x_ptr, self.rot_buf.ptr as *mut f32, self.gate_buf.ptr as *mut f32, self.up_buf.ptr as *mut f32, self.act_buf.ptr as *mut f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b, act_i)?;
                }
                StdFfn::MoeStacked(moe) => {
                    let sc = self.stacked_moe_scratch.as_ref().ok_or_else(|| anyhow::anyhow!("missing stacked moe scratch"))?;
                    let dst_routed = if moe.shared.is_some() { &self.moe_accum } else { &self.proj_out };
                    let defer_moe_red = b >= 2
                        && moe.shared.is_some()
                        && moe.shared_gate.is_some()
                        && self.tp_world <= 1
                        && (n_embd & 3) == 0
                        && self.hc.as_ref().map_or(false, |h| h.hc_mult <= 4 && h.layers[li].ffn.fused_inject);
                    if defer_moe_red {
                        unsafe { ops_ext::rad_llm_moe_defer_reduce(self.moe_accum.ptr as *const f32, 1); }
                    }
                    let sh_fused = if moe.shared.is_some() && b <= 191 {
                        q4hc::run_stacked_moe_routed_with_shared(s, moe, sc, &self.cfg, &self.norm_buf, &self.xq_buf, &self.router_logits, dst_routed, &self.act_buf, &self.proj_out, b, act_i, ffn_q8_ready, None)?
                    } else {
                        q4hc::run_stacked_moe_routed(s, moe, sc, &self.cfg, &self.norm_buf, &self.xq_buf, &self.router_logits, dst_routed, b, act_i, ffn_q8_ready)?;
                        false
                    };
                    if defer_moe_red {
                        unsafe { ops_ext::rad_llm_moe_defer_reduce(std::ptr::null(), 0); }
                    }
                    if let Some(ref sh) = moe.shared {
                        let can_fuse_next = li + 1 < self.layers.len() && self.ple.as_ref().map_or(true, |p| p.layer_slot_idx(global_li + 1).is_none());
                        if !sh_fused {
                            Self::run_dense_mlp_on(s, sh, self.hadamard.as_ref(), self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.rot_buf.ptr as *mut f32, self.gate_buf.ptr as *mut f32, self.up_buf.ptr as *mut f32, self.act_buf.ptr as *mut f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b, act_i)?;
                        }
                        if let (Some(ref sg), Some(ref hc)) = (&moe.shared_gate, &self.hc) {
                            if self.tp_world <= 1 {
                                if can_fuse_next && hc.try_post_ffn_shared_moe_next_norm(s, li, &self.norm_buf, sg, &self.proj_out, &self.moe_accum, self.xq_buf.ptr, b, self.cfg.rms_eps) { hc_post_ffn_done = true; hc_next_norm_done = true; }
                                else if hc.try_post_ffn_shared_moe(s, li, &self.norm_buf, sg, &self.proj_out, &self.moe_accum, b) { hc_post_ffn_done = true; }
                            }
                        }
                        if !hc_post_ffn_done {
                            if let Some(ref sg) = moe.shared_gate {
                                q4hc::apply_shared_expert_gate_dev(s, &self.norm_buf, sg, &self.proj_out, n_embd, b)?;
                            }
                            unsafe { ops_ext::rad_llm_res_add_batch(s, self.proj_out.ptr as *mut f32, self.moe_accum.ptr as *const f32, n_embd_i, b as i32); }
                        }
                    }
                }
                _ => anyhow::bail!("unsupported ffn in mixed_verify_and_prefill"),
            }
            if let Some(ref hc) = self.hc {
                if !hc_post_ffn_done {
                    hc.post_sublayer(s, li, true, &self.proj_out, b)?;
                }
                if !d_cap_ptr.is_null() && !use_block_input_tap {
                    if let Some(ci) = target_layer_ids.iter().position(|&lid| lid == li) {
                        hc.mean_collapse_to(s, unsafe { d_cap_ptr.add(ci * b * n_embd) }, b);
                    }
                }
            } else {
                let cap_ci = if !d_cap_ptr.is_null() { target_layer_ids.iter().position(|&lid| lid == li) } else { None };
                if cap_ci.is_none() && li + 1 < self.layers.len() {
                    has_pending_res = true;
                    pending_post_ffn = layer.post_ffn_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                } else {
                    if let Some(ref pfn) = layer.post_ffn_norm {
                        unsafe { ops_ext::rad_llm_rmsnorm(s, self.proj_out.ptr as *const f32, pfn.ptr as *const f32, self.proj_out.ptr as *mut f32, n_embd_i, b as i32, self.cfg.rms_eps, self.cfg.norm_weight_offset); }
                    }
                    unsafe { ops_ext::rad_llm_res_add_batch(s, self.cur.ptr as *mut f32, self.proj_out.ptr as *const f32, n_embd_i, b as i32); }
                    if let Some(ci) = cap_ci {
                        unsafe {
                            let dst = d_cap_ptr.add(ci * b * n_embd) as *mut core::ffi::c_void;
                            rad_hip::hipMemcpyAsync(dst, self.cur.ptr, b * n_embd * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                        }
                    }
                }
            }
        }
        let skip_out_norm = self.hc.as_ref().map(|h| h.out_norm.is_some()).unwrap_or(false);
        if let Some(ref hc) = self.hc {
            hc.sync_prefill_bf16(s, b, self.layers.len(), self.layers.len(), false, &mut hc_bf16_on);
            let _ = hc.collapse_to_out(s, &self.cur, self.xq_buf.ptr, b, self.cfg.rms_eps, self.cfg.norm_weight_offset, false)?;
        }
        let mut out_idx: Vec<i32> = Vec::with_capacity(out_n);
        for i in 0..b_dec {
            out_idx.push(i as i32);
        }
        for u in 0..n_pf {
            out_idx.push((offsets[n_dec + u] + lengths[n_dec + u] - 1) as i32);
        }
        let gathered = (n_embd & 3) == 0 && unsafe {
            ops_ext::rad_llm_cap_gather_f32(s, self.cur.ptr as *const f32, self.proj_out.ptr as *mut f32, out_idx.as_ptr(), b as i32, n_embd as i32, 1, out_n as i32) == 0
        };
        if !gathered {
            for (di, &si) in out_idx.iter().enumerate() {
                unsafe { rad_hip::hipMemcpyAsync((self.proj_out.ptr as *mut f32).add(di * n_embd) as *mut core::ffi::c_void, (self.cur.ptr as *const f32).add(si as usize * n_embd) as *const core::ffi::c_void, n_embd * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s); }
            }
        }
        let base_head_ptr = if skip_out_norm {
            self.proj_out.ptr as *const f32
        } else {
            unsafe { ops_ext::rad_llm_rmsnorm(s, self.proj_out.ptr as *const f32, self.out_norm.ptr as *const f32, self.norm_buf.ptr as *mut f32, n_embd_i, out_n as i32, self.cfg.rms_eps, self.cfg.norm_weight_offset); }
            self.norm_buf.ptr as *const f32
        };
        let head_x_ptr = if self.rot_lm_head {
            if let Some(ref h) = self.hadamard {
                unsafe { ops_ext::rad_llm_fwht(s, base_head_ptr, h.signs_ptr(n_embd), self.rot_buf.ptr as *mut f32, n_embd_i, out_n as i32, h.block_size as i32, h.fwd_mode(), 0, 0, 0); }
                self.rot_buf.ptr as *const f32
            } else {
                base_head_ptr
            }
        } else {
            base_head_ptr
        };
        let d_out_ptr = self.tree_state.as_ref().unwrap().d_out_toks.ptr as *mut i32;
        let vocab = self.cfg.vocab_size;
        let mut all_greedy = true;
        for c in dec_sample_cfgs.iter().chain(pf_sample_cfgs.iter()) {
            if let Some(sc) = c {
                if sc.0 > 1e-5 { all_greedy = false; break; }
            }
        }
        let mut screened_ok = false;
        if self.can_screen_lm_head(out_n) {
            if let (Some(ref head), Some(w_fmt)) = (&self.lm_head, self.lm_head_screen_fmt()) {
                unsafe { ops::rad_quantize_q8_1(s, head_x_ptr, self.xq_buf.ptr, n_embd_i, out_n as i32); }
                let xq_p = self.xq_buf.ptr as *const core::ffi::c_void;
                let rc = unsafe {
                    ops_ext::rad_llm_lm_head_screen_sample(
                        s, head.w.ptr as *const u8, w_fmt, xq_p, head_x_ptr,
                        vocab as i32, n_embd_i, out_n as i32, 0, 0,
                        self.cfg.final_logit_softcap, 0.0, if all_greedy { 0 } else { -2 }, 1.0, 0.0, 0,
                        d_out_ptr, std::ptr::null_mut(),
                    )
                };
                if rc == 0 {
                    if all_greedy {
                        screened_ok = true;
                    } else {
                        let mut r_idxs = Vec::with_capacity(out_n);
                        let mut temps = Vec::with_capacity(out_n);
                        let mut top_ks = Vec::with_capacity(out_n);
                        let mut top_ps = Vec::with_capacity(out_n);
                        let mut min_ps = Vec::with_capacity(out_n);
                        let mut seeds = Vec::with_capacity(out_n);
                        for u in 0..n_dec {
                            let off = offsets[u];
                            let ku = lengths[u];
                            let (t, tk, tp, mp, sd) = dec_sample_cfgs[u].unwrap_or((0.0, 0, 1.0, 0.0, 0));
                            for j in 0..ku {
                                r_idxs.push((off + j) as i32);
                                temps.push(t); top_ks.push(tk); top_ps.push(tp); min_ps.push(mp);
                                seeds.push(if t > 1e-5 { sd ^ ((j as u64).wrapping_mul(0x9e3779b97f4a7c15u64)) } else { 0 });
                            }
                        }
                        for u in 0..n_pf {
                            let (t, tk, tp, mp, sd) = pf_sample_cfgs[u].unwrap_or((0.0, 0, 1.0, 0.0, 0));
                            r_idxs.push((b_dec + u) as i32);
                            temps.push(t); top_ks.push(tk); top_ps.push(tp); min_ps.push(mp); seeds.push(sd);
                        }
                        let rc2 = unsafe {
                            ops_ext::rad_llm_lm_head_screen_sample_multi(
                                s, head.w.ptr as *const u8, w_fmt, xq_p, vocab as i32, n_embd_i,
                                self.cfg.final_logit_softcap,
                                r_idxs.as_ptr(), temps.as_ptr(), top_ks.as_ptr(), top_ps.as_ptr(), min_ps.as_ptr(), seeds.as_ptr(),
                                r_idxs.len() as i32, d_out_ptr,
                            )
                        };
                        screened_ok = rc2 == 0;
                    }
                }
            }
        }
        if !screened_ok {
            let logits_ptr = self.tree_state.as_ref().unwrap().d_tree_logits.ptr as *mut f32;
            if let Some(ref head) = self.lm_head {
                head.matmul(s, head_x_ptr, self.xq_buf.ptr, logits_ptr, out_n)?;
            } else {
                unsafe {
                    ops::rad_quantize_q8_1(s, head_x_ptr, self.xq_buf.ptr, n_embd_i, out_n as i32);
                    ops::rad_gemm_q8_0_sudot4(s, self.tok_embd.ptr as *const u8, self.xq_buf.ptr, logits_ptr, vocab as i32, n_embd_i, out_n as i32);
                }
            }
            if all_greedy {
                unsafe { ops::rad_softcap_argmax_batch(s, logits_ptr, self.cfg.final_logit_softcap, vocab as i32, vocab as i32, d_out_ptr, out_n as i32); }
            } else {
                for u in 0..n_dec {
                    let off = offsets[u];
                    let ku = lengths[u];
                    unsafe {
                        if let Some((t, tk, tp, mp, sd)) = dec_sample_cfgs[u] {
                            if t > 1e-5 { ops_ext::rad_llm_sample_topk_topp(s, (logits_ptr as *const f32).add(off * vocab), d_out_ptr.add(off), vocab as i32, ku as i32, t, tk, tp, mp, sd); }
                            else { ops::rad_softcap_argmax_batch(s, logits_ptr.add(off * vocab), self.cfg.final_logit_softcap, vocab as i32, vocab as i32, d_out_ptr.add(off), ku as i32); }
                        } else {
                            ops::rad_softcap_argmax_batch(s, logits_ptr.add(off * vocab), self.cfg.final_logit_softcap, vocab as i32, vocab as i32, d_out_ptr.add(off), ku as i32);
                        }
                    }
                }
                for u in 0..n_pf {
                    let row = b_dec + u;
                    unsafe {
                        if let Some((t, tk, tp, mp, sd)) = pf_sample_cfgs[u] {
                            if t > 1e-5 { ops_ext::rad_llm_sample_topk_topp(s, (logits_ptr as *const f32).add(row * vocab), d_out_ptr.add(row), vocab as i32, 1, t, tk, tp, mp, sd); }
                            else { ops::rad_softcap_argmax_batch(s, logits_ptr.add(row * vocab), self.cfg.final_logit_softcap, vocab as i32, vocab as i32, d_out_ptr.add(row), 1); }
                        } else {
                            ops::rad_softcap_argmax_batch(s, logits_ptr.add(row * vocab), self.cfg.final_logit_softcap, vocab as i32, vocab as i32, d_out_ptr.add(row), 1);
                        }
                    }
                }
            }
        }
        unsafe { rad_hip::hipStreamSynchronize(s); }
        let mut out_flat = vec![0i32; out_n];
        let raw = unsafe { std::slice::from_raw_parts_mut(out_flat.as_mut_ptr() as *mut u8, out_n * 4) };
        let rc = unsafe { rad_hip::hipMemcpy(raw.as_mut_ptr() as *mut core::ffi::c_void, d_out_ptr as *const core::ffi::c_void, out_n * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST) };
        if rc != rad_hip::HIP_SUCCESS {
            anyhow::bail!("hipMemcpy d_out_toks failed rc={rc}");
        }
        for u in 0..n_pf {
            let sq = pf_seqs[u];
            if sq == 0 {
                self.pos = lengths[n_dec + u];
            } else if let Some(ref mut m) = self.multi {
                m.extra[sq - 1].pos = lengths[n_dec + u];
            }
        }
        if let Some(dr) = dr_opt {
            let inj_lim = dr.inj_chunk().max(256);
            let mut done = vec![0usize; n_pf];
            loop {
                let mut b_seqs = Vec::with_capacity(n_pf);
                let mut b_offs = Vec::with_capacity(n_pf);
                let mut b_lens = Vec::with_capacity(n_pf);
                let mut b_pos0 = Vec::with_capacity(n_pf);
                let mut tot = 0usize;
                for u in 0..n_pf {
                    let rem = lengths[n_dec + u].saturating_sub(done[u]);
                    if rem == 0 { continue; }
                    let space = inj_lim.saturating_sub(tot);
                    if space == 0 { break; }
                    let take = rem.min(space);
                    b_seqs.push(pf_seqs[u]);
                    b_offs.push(offsets[n_dec + u] + done[u]);
                    b_lens.push(take);
                    b_pos0.push(done[u]);
                    done[u] += take;
                    tot += take;
                }
                if tot == 0 { break; }
                dr.inject_accepted_multi_dev(self, &b_seqs, &b_offs, &b_lens, &b_pos0)?;
            }
        }
        let mut dec_preds = Vec::with_capacity(n_dec);
        for u in 0..n_dec {
            dec_preds.push(out_flat[offsets[u]..offsets[u] + lengths[u]].to_vec());
        }
        let pf_first_toks = out_flat[b_dec..out_n].to_vec();
        Ok((dec_preds, pf_first_toks))
    }

    pub fn warm_multi_verify_graphs(&mut self, dr: &mut UBTreeDrafter, configs: &[(usize, usize)]) {
        if self.tt_qwen4.is_some()
            || self.tt_muse().is_some()
            || cfg!(target_os = "macos")
            || std::env::var("RAD_MULTI_GRAPH").map(|v| v == "0").unwrap_or(false)
            || std::env::var("RAD_STD_NO_GRAPH").map(|v| v == "1").unwrap_or(false)
        {
            return;
        }
        let max_s = self.multi.as_ref().map(|m| m.max_seqs).unwrap_or(1).min(dr.multi_max_seqs());
        let tids = dr.target_layer_ids.clone();
        let dev_ptrs_lvl = unsafe { ops_ext::rad_llm_multi_dev_ptrs_supported() };
        let dev_ptrs_ok = dev_ptrs_lvl > 0 && (self.kv_tq_bits == 0 || (dev_ptrs_lvl >= 2 && self.cfg.head_dim == 256));
        let mut shapes: Vec<(Vec<usize>, usize)> = configs
            .iter()
            .filter(|&&(n_u, k_len)| n_u >= 1 && n_u <= max_s && k_len >= 2 && n_u * k_len <= 64)
            .map(|&(n_u, k_len)| ((0..n_u).collect(), k_len))
            .collect();
        if !dev_ptrs_ok {
            if max_s >= 4 {
                shapes.push((vec![1, 2, 3], 2));
                shapes.push((vec![2, 3], 6));
                shapes.push((vec![0, 1, 3], 6));
                shapes.push((vec![0, 2, 3], 6));
                shapes.push((vec![1, 2, 3], 6));
            }
            if max_s >= 8 {
                for skip in 0..7usize {
                    let s7: Vec<usize> = (0..8).filter(|&i| i != skip).collect();
                    shapes.push((s7.clone(), 4));
                    shapes.push((s7, 6));
                }
            }
        }
        let warm_sample = Some((0.7f32, 20i32, 0.95f32, 0.0f32, 42u64));
        for (seqs, k_len) in shapes {
            let n_u = seqs.len();
            let chains: Vec<Vec<i32>> = vec![vec![1i32; k_len]; n_u];
            let anchors: Vec<i32> = vec![1i32; n_u];
            let cfgs: Vec<Option<(f32, i32, f32, f32, u64)>> = vec![None; n_u];
            let cfgs_s: Vec<Option<(f32, i32, f32, f32, u64)>> = vec![warm_sample; n_u];
            for &sq in &seqs {
                self.reset_seq(sq);
                dr.reset_seq(sq);
            }
            let _ = dr.draft_multi(&seqs, &anchors, self, k_len);
            let _ = dr.draft_multi(&seqs, &anchors, self, k_len);
            for bk in 0..2usize {
                if let Some(st) = self.tree_state.as_mut() { st.gdn_cur_bank = bk; }
                let _ = self.verify_multi_chains(&seqs, &chains, &tids, &cfgs);
                if let Some(st) = self.tree_state.as_mut() { st.gdn_cur_bank = bk; }
                let _ = self.verify_multi_chains(&seqs, &chains, &tids, &cfgs);
                if let Some(st) = self.tree_state.as_mut() { st.gdn_cur_bank = bk; }
                let _ = self.verify_multi_chains(&seqs, &chains, &tids, &cfgs_s);
                if let Some(st) = self.tree_state.as_mut() { st.gdn_cur_bank = bk; }
                let _ = self.verify_multi_chains(&seqs, &chains, &tids, &cfgs_s);
            }
            for &sq in &seqs {
                self.reset_seq(sq);
                dr.reset_seq(sq);
            }
        }
        if dev_ptrs_lvl >= 2 && (self.kv_tq_bits == 0 || self.cfg.head_dim == 256) {
            let hetero_specs: &[(&[usize], usize)] = &[
                (&[5, 5, 5, 4, 4, 3, 3, 3], 5),
                (&[6, 6, 5, 4, 3, 3, 3, 2], 6),
                (&[8, 6, 5, 4, 3, 2, 2, 2], 8),
                (&[6, 6, 5, 5, 4, 3, 3], 6),
                (&[8, 6, 5, 5, 4, 2, 2], 8),
                (&[6, 6, 6, 5, 5, 4], 6),
                (&[8, 6, 6, 4, 4, 4], 8),
                (&[6, 6, 6, 5, 5], 6),
                (&[8, 6, 6, 4, 4], 8),
                (&[6, 6, 6, 6], 6),
                (&[8, 6, 6, 4], 8),
                (&[6, 6, 6], 6),
                (&[8, 6, 4], 8),
                (&[6, 6], 6),
                (&[8, 6], 8),
                (&[3], 3),
                (&[8], 8),
            ];
            for &(lens, draft_k) in hetero_specs {
                let n_u = lens.len();
                if n_u > max_s || draft_k > dr.block_size {
                    continue;
                }
                let seqs: Vec<usize> = (0..n_u).collect();
                let anchors: Vec<i32> = vec![1i32; n_u];
                let chains: Vec<Vec<i32>> = lens.iter().map(|&l| vec![1i32; l]).collect();
                let cfgs: Vec<Option<(f32, i32, f32, f32, u64)>> = vec![None; n_u];
                let cfgs_s: Vec<Option<(f32, i32, f32, f32, u64)>> = vec![warm_sample; n_u];
                for &sq in &seqs {
                    self.reset_seq(sq);
                    dr.reset_seq(sq);
                }
                let _ = dr.draft_multi_packed(&seqs, &anchors, lens, self);
                let _ = dr.draft_multi_packed(&seqs, &anchors, lens, self);
                let _ = dr.draft_multi(&seqs, &anchors, self, draft_k);
                let _ = dr.draft_multi(&seqs, &anchors, self, draft_k);
                for bk in 0..2usize {
                    if let Some(st) = self.tree_state.as_mut() { st.gdn_cur_bank = bk; }
                    let _ = self.verify_multi_chains(&seqs, &chains, &tids, &cfgs);
                    if let Some(st) = self.tree_state.as_mut() { st.gdn_cur_bank = bk; }
                    let _ = self.verify_multi_chains(&seqs, &chains, &tids, &cfgs);
                    if let Some(st) = self.tree_state.as_mut() { st.gdn_cur_bank = bk; }
                    let _ = self.verify_multi_chains(&seqs, &chains, &tids, &cfgs_s);
                    if let Some(st) = self.tree_state.as_mut() { st.gdn_cur_bank = bk; }
                    let _ = self.verify_multi_chains(&seqs, &chains, &tids, &cfgs_s);
                }
                let mut inj_offs = Vec::with_capacity(n_u);
                let mut cur_io = 0usize;
                for &l in lens {
                    inj_offs.push(cur_io);
                    cur_io += l;
                }
                let inj_pos0 = vec![0usize; n_u];
                let inj_a1 = vec![1usize; n_u];
                let _ = dr.inject_accepted_multi_dev(self, &seqs, &inj_offs, &inj_a1, &inj_pos0);
                let _ = dr.inject_accepted_multi_dev(self, &seqs, &inj_offs, &inj_a1, &inj_pos0);
                let sum_l: usize = lens.iter().sum();
                if sum_l > n_u {
                    let _ = dr.inject_accepted_multi_dev(self, &seqs, &inj_offs, lens, &inj_pos0);
                    let _ = dr.inject_accepted_multi_dev(self, &seqs, &inj_offs, lens, &inj_pos0);
                }
                for &sq in &seqs {
                    self.reset_seq(sq);
                    dr.reset_seq(sq);
                }
            }
        }
        self.reset_seq(0);
        dr.reset_seq(0);
        if self.max_batch >= 128 && self.max_ctx > 130 {
            let wt = vec![1i32; 128];
            let _ = self.prefill_seq(0, &wt);
            self.reset_seq(0);
        }
        if self.max_batch >= 512 && self.max_ctx > 520 {
            let wt = vec![1i32; 512];
            let _ = self.prefill_seq(0, &wt);
            self.reset_seq(0);
        }
        if self.max_batch >= 2048 && self.max_ctx > 2100 {
            let wt = vec![1i32; 2048];
            let _ = self.prefill_seq(0, &wt);
            self.reset_seq(0);
        }
        let max_k_single = dr.block_size.clamp(8, 16);
        let warm_positions: Vec<usize> = if self.qsa.is_some() && self.max_ctx > 1100 {
            vec![0usize, 1040usize]
        } else {
            vec![0usize]
        };
        for &warm_pos in &warm_positions {
            for k_len in 2..=max_k_single {
                let toks = vec![1i32; k_len];
                let parents: Vec<i32> = (0..k_len).map(|i| i as i32 - 1).collect();
                let depths: Vec<i32> = (0..k_len).map(|i| i as i32).collect();
                let anc: Vec<u64> = (0..k_len).map(|i| (1u64 << (i + 1)) - 1).collect();
                for bk in 0..2usize {
                    self.reset_seq(0);
                    self.pos = warm_pos;
                    if let Some(st) = self.tree_state.as_mut() { st.gdn_cur_bank = bk; }
                    let _ = self.verify_ubtree(&toks, &parents, &depths, &anc, &tids);
                    if let Some(st) = self.tree_state.as_mut() { st.gdn_cur_bank = bk; }
                    let _ = self.verify_ubtree(&toks, &parents, &depths, &anc, &tids);
                    self.reset_seq(0);
                    self.pos = warm_pos;
                    if let Some(st) = self.tree_state.as_mut() { st.gdn_cur_bank = bk; }
                    let _ = self.verify_ubtree_sampled(&toks, &parents, &depths, &anc, &tids, warm_sample);
                    if let Some(st) = self.tree_state.as_mut() { st.gdn_cur_bank = bk; }
                    let _ = self.verify_ubtree_sampled(&toks, &parents, &depths, &anc, &tids, warm_sample);
                }
            }
        }
        self.reset_seq(0);
        dr.reset_seq(0);
        if self.max_batch >= 160 && self.max_ctx > 256 {
            let wt = vec![1i32; 160];
            if let Ok(Some(mut tok)) = self.prefill_seq_chunk_with_ubtree(0, dr, &wt, 0, wt.len(), true) {
                for _ in 0..3 {
                    let p0 = self.pos;
                    if let Ok(prop) = dr.draft_tree(tok, self, max_k_single) {
                        if let Ok(preds) = self.verify_ubtree(&prop.tokens, &prop.parents, &prop.depths, &prop.anc, &tids) {
                            let _ = self.commit_ubtree_async(&[0]);
                            let _ = dr.inject_accepted_path_dev(self, &[0], p0);
                            tok = preds[0];
                        }
                    }
                }
            }
        }
        self.reset_seq(0);
        dr.reset_seq(0);
    }
}
