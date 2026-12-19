use anyhow::Result;
use rad_cuda::comm::Tp2Comm;
use rad_cuda::{CudaBuf, CudaFail, CudaPinnedBuf};
use crate::config::DeepseekV41Config;
use crate::cuda_ops;
use crate::engine::{MAX_BATCH, MAX_KV_SLOTS, SW_TOTAL_RING};
use crate::safetensors::SafetensorsIndex;
use crate::weights::{
    f16_to_f32, load_f16_and_i8_row_shard, load_f16_bytes_replicated_opt, load_raw_buf_replicated,
    load_raw_bytes_replicated, Exl3Linear, LayerWeights,
};

pub struct MtpKvCache {
    pub k_cache: CudaBuf,
}

pub struct DsparkMtp {
    pub main_norm: CudaBuf,
    pub main_proj: Exl3Linear,
    pub final_norm: CudaBuf,
    pub markov_embed: CudaBuf,
    #[allow(dead_code)]
    pub markov_head: CudaBuf,
    pub markov_head_i8: CudaBuf,
    pub markov_head_scale: CudaBuf,
    pub markov_head_l2: CudaBuf,
    pub d_base_top2: CudaBuf,
    pub conf_head: Option<CudaBuf>,
    pub conf_mk_bias: Vec<f32>,
    pub d_conf_base: CudaPinnedBuf,
    pub layers: Vec<LayerWeights>,
    pub kv_caches: Vec<MtpKvCache>,
    pub d_taps_f16: CudaBuf,
    pub d_main_proj: CudaBuf,
    pub d_main_x: CudaBuf,
    #[allow(dead_code)]
    pub d_logits_row: CudaBuf,
    pub d_hfd_f: CudaBuf,
    pub d_hfd_b: CudaBuf,
    pub d_hfd_act: CudaBuf,
    pub d_sl_ids: CudaBuf,
    pub d_sl_scores: CudaBuf,
    pub d_mk_state: CudaPinnedBuf,
    pub d_mk_cand_loc: CudaBuf,
    pub d_mk_cand_peer: CudaBuf,
    pub d_sam_sp_table: CudaPinnedBuf,
    pub hfd_slots: usize,
    pub hfd_v_local: usize,
    pub last_ctx_row: usize,
}

impl DsparkMtp {
    pub fn load(
        mut idx: Option<&mut SafetensorsIndex>,
        cfg: &DeepseekV41Config,
        _max_ctx: usize,
        comm: &mut Tp2Comm,
    ) -> Result<Self> {
        let tc = &cfg.text_config;
        let n_mtp = tc.num_nextn_predict_layers;
        let main_norm = load_raw_buf_replicated(idx.as_deref_mut(), "mtp.0.main_norm.weight", comm)?;
        let main_proj = Exl3Linear::load_replicated(idx.as_deref_mut(), "mtp.0.main_proj", comm)?;
        let final_norm = load_raw_buf_replicated(idx.as_deref_mut(), &format!("mtp.{}.norm.weight", n_mtp - 1), comm)?;
        let (emb_name, head_name) = if let Some(ref i) = idx {
            let e0 = format!("mtp.{}.markov_head.embed.weight", n_mtp - 1);
            let h0 = format!("mtp.{}.markov_head.head.weight", n_mtp - 1);
            if i.contains(&e0) {
                (e0, h0)
            } else {
                (
                    format!("mtp.{}.markov_head.markov_w1.weight", n_mtp - 1),
                    format!("mtp.{}.markov_head.markov_w2.weight", n_mtp - 1),
                )
            }
        } else {
            (String::new(), String::new())
        };
        let markov_embed_raw = load_raw_bytes_replicated(idx.as_deref_mut(), &emb_name, comm)?;
        let mut markov_embed = CudaBuf::new(markov_embed_raw.len()).map_err(CudaFail)?;
        markov_embed.copy_from(&markov_embed_raw, None).map_err(CudaFail)?;
        let m_rank = tc.dspark_markov_rank.max(1);
        let d = tc.hidden_size;
        let conf_name = format!("mtp.{}.confidence_head.proj.weight", n_mtp - 1);
        let (conf_head, conf_mk_bias) = if let Some(cb) = load_f16_bytes_replicated_opt(idx.as_deref_mut(), &conf_name, comm)? {
            if cb.len() >= d * 2 {
                let mut buf = CudaBuf::new(d * 2).map_err(CudaFail)?;
                buf.copy_from(&cb[..d * 2], None).map_err(CudaFail)?;
                let mut mk_bias = Vec::new();
                if cb.len() >= (d + m_rank) * 2 && markov_embed_raw.len() == tc.vocab_size * m_rank * 2 {
                    let mut tail = vec![0.0f32; m_rank];
                    for j in 0..m_rank {
                        let off = (d + j) * 2;
                        tail[j] = f16_to_f32(u16::from_le_bytes([cb[off], cb[off + 1]]));
                    }
                    mk_bias.resize(tc.vocab_size, 0.0f32);
                    for v in 0..tc.vocab_size {
                        let base = v * m_rank * 2;
                        let mut acc = 0.0f32;
                        for j in 0..m_rank {
                            let u = u16::from_le_bytes([markov_embed_raw[base + j * 2], markov_embed_raw[base + j * 2 + 1]]);
                            let w = f32::from_bits((u as u32) << 16);
                            acc += w * tail[j];
                        }
                        mk_bias[v] = acc;
                    }
                }
                (Some(buf), mk_bias)
            } else {
                (None, Vec::new())
            }
        } else {
            (None, Vec::new())
        };
        let (markov_head, markov_head_i8, markov_head_scale) = load_f16_and_i8_row_shard(
            idx.as_deref_mut(),
            &head_name,
            m_rank,
            comm,
        )?;
        let mut layers = Vec::with_capacity(n_mtp);
        let mut kv_caches = Vec::with_capacity(n_mtp);
        for i in 0..n_mtp {
            layers.push(LayerWeights::load_prefix(
                idx.as_deref_mut(),
                cfg,
                &format!("mtp.{i}"),
                tc.dspark_n_routed_experts,
                comm,
            )?);
            kv_caches.push(MtpKvCache {
                k_cache: CudaBuf::new(SW_TOTAL_RING * tc.head_dim * 2).map_err(CudaFail)?,
            });
        }
        let vocab_local = tc.vocab_size / comm.world_size();
        let markov_head_l2 = CudaBuf::new(vocab_local * 4).map_err(CudaFail)?;
        let d_base_top2 = CudaBuf::new(64 * 16).map_err(CudaFail)?;
        unsafe {
            cuda_ops::rad_cuda_markov_head_l2_f16(
                markov_head_i8.ptr,
                markov_head_scale.ptr,
                markov_head_l2.ptr,
                vocab_local as i32,
                m_rank as i32,
                std::ptr::null_mut(),
            );
        }
        let hfd_slots = MAX_KV_SLOTS;
        let d_hfd_f = CudaBuf::new(hfd_slots * vocab_local * 16 * 2).map_err(CudaFail)?;
        let d_hfd_b = CudaBuf::new(hfd_slots * vocab_local * 2).map_err(CudaFail)?;
        let d_hfd_act = CudaBuf::new(hfd_slots * vocab_local).map_err(CudaFail)?;
        unsafe {
            for s in 0..hfd_slots {
                let fp = (d_hfd_f.ptr as *mut u8).add(s * vocab_local * 16 * 2) as *mut core::ffi::c_void;
                let bp = (d_hfd_b.ptr as *mut u8).add(s * vocab_local * 2) as *mut core::ffi::c_void;
                let ap = (d_hfd_act.ptr as *mut u8).add(s * vocab_local) as *mut core::ffi::c_void;
                cuda_ops::rad_cuda_hfd_reset_slot(fp, bp, ap, vocab_local as i32, std::ptr::null_mut());
            }
        }
        Ok(Self {
            main_norm,
            main_proj,
            final_norm,
            markov_embed,
            markov_head,
            markov_head_i8,
            markov_head_scale,
            markov_head_l2,
            d_base_top2,
            conf_head,
            conf_mk_bias,
            d_conf_base: CudaPinnedBuf::new(64 * 4).map_err(CudaFail)?,
            layers,
            kv_caches,
            d_taps_f16: CudaBuf::new(MAX_BATCH * 3 * d * 2).map_err(CudaFail)?,
            d_main_proj: CudaBuf::new(MAX_BATCH * d * 2).map_err(CudaFail)?,
            d_main_x: CudaBuf::new(MAX_BATCH * d * 2).map_err(CudaFail)?,
            d_logits_row: CudaBuf::new(vocab_local * 2).map_err(CudaFail)?,
            d_hfd_f,
            d_hfd_b,
            d_hfd_act,
            d_sl_ids: CudaBuf::new(64 * 1024 * 4).map_err(CudaFail)?,
            d_sl_scores: CudaBuf::new(64 * 1024 * 4).map_err(CudaFail)?,
            d_mk_state: CudaPinnedBuf::new(1024).map_err(CudaFail)?,
            d_mk_cand_loc: CudaBuf::new(128).map_err(CudaFail)?,
            d_mk_cand_peer: CudaBuf::new(128).map_err(CudaFail)?,
            d_sam_sp_table: CudaPinnedBuf::new(8 * std::mem::size_of::<RadSamSpTable>()).map_err(CudaFail)?,
            hfd_slots,
            hfd_v_local: vocab_local,
            last_ctx_row: 0,
        })
    }
}

pub fn prediction_draft(pred_ids: &[i32], history: &[i32], anchor: i32, max_k: usize) -> Option<Vec<i32>> {
    prediction_draft_cfg(pred_ids, history, anchor, max_k, 0)
}

pub fn prediction_draft_cfg(
    pred_ids: &[i32],
    history: &[i32],
    anchor: i32,
    max_k: usize,
    last_acc: usize,
) -> Option<Vec<i32>> {
    if pred_ids.len() < 4 || max_k < 4 {
        return None;
    }
    let n = history.len();
    let mut best_pos: Option<usize> = None;
    let mut best_len = 0usize;
    for i in 0..pred_ids.len().saturating_sub(3) {
        if pred_ids[i] != anchor {
            continue;
        }
        let mut mlen = 1usize;
        let max_back = 32usize.min(i).min(n);
        while mlen <= max_back && pred_ids[i - mlen] == history[n - mlen] {
            mlen += 1;
        }
        let min_req = if i == 0 { 1 } else { 2 };
        if mlen >= min_req && mlen > best_len {
            best_len = mlen;
            best_pos = Some(i);
            if mlen >= 16 {
                break;
            }
        }
    }
    let pos = best_pos?;
    let cap_k = if last_acc >= 32 {
        max_k.min(64)
    } else if last_acc >= 16 || best_len >= 8 {
        max_k.min(32)
    } else if last_acc >= 8 || best_len >= 4 {
        max_k.min(24)
    } else {
        max_k.min(16)
    };
    let avail = (pred_ids.len() - pos).min(cap_k);
    if avail < 4 {
        return None;
    }
    let take = if avail >= 64 {
        64
    } else if avail >= 48 {
        48
    } else if avail >= 32 {
        32
    } else if avail >= 24 {
        24
    } else if avail >= 16 {
        16
    } else if avail >= 12 {
        12
    } else if avail >= 8 {
        8
    } else {
        avail
    };
    let mut out = Vec::with_capacity(take);
    out.push(anchor);
    out.extend_from_slice(&pred_ids[(pos + 1)..(pos + take)]);
    Some(out)
}

fn baker_renaming_probe(history: &[i32], extra: &[i32], max_k: usize) -> Option<Vec<i32>> {
    let n = history.len();
    let el = extra.len();
    let vlen = n + el;
    if n < 16 || vlen < 12 || max_k < 2 {
        return None;
    }
    let at_v = |idx: usize| -> i32 {
        if idx < n { history[idx] } else { extra[idx - n] }
    };
    let scan_lo = n.saturating_sub(4096);
    let stop_p = n.saturating_sub(2);
    let cap = max_k.min(16);
    let min_baker = if el > 0 { 2usize } else { 3usize };
    for &w in &[8usize, 6usize] {
        if vlen < w + 4 {
            continue;
        }
        let q0 = vlen - w;
        let mut best_len = 0usize;
        let mut best_buf = [0i32; 16];
        let mut off = w - 1;
        let mut anchor_hits: Vec<(usize, usize)> = Vec::new();
        while off >= 1 {
            let qa = at_v(q0 + off - 1);
            let qb = at_v(q0 + off);
            let mut found = 0usize;
            let mut p = stop_p.saturating_sub(1);
            while p >= scan_lo + off {
                if history[p] == qb && history[p - 1] == qa {
                    anchor_hits.push((off, p));
                    found += 1;
                    if found >= 4 {
                        break;
                    }
                }
                p -= 1;
            }
            if found >= 2 {
                break;
            }
            anchor_hits.clear();
            off -= 1;
        }
        if anchor_hits.is_empty() {
            continue;
        }
        for &(aoff, p) in &anchor_hits {
            if p < aoff {
                continue;
            }
            let h0 = p - aoff;
            let h_end = h0 + w;
            if h_end >= stop_p || h_end + min_baker > n {
                continue;
            }
            let mut rm_src = [0i32; 4];
            let mut rm_dst = [0i32; 4];
            let mut n_rm = 0usize;
            let mut n_lit = 0usize;
            let mut ok = true;
            for j in 0..w {
                let ht = history[h0 + j];
                let qt = at_v(q0 + j);
                if ht == qt {
                    n_lit += 1;
                } else {
                    let mut mapped = None;
                    for r in 0..n_rm {
                        if rm_src[r] == ht {
                            if rm_dst[r] != qt {
                                ok = false;
                            }
                            mapped = Some(r);
                            break;
                        }
                        if rm_dst[r] == qt {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        break;
                    }
                    if mapped.is_none() {
                        if n_rm >= 4 {
                            ok = false;
                            break;
                        }
                        rm_src[n_rm] = ht;
                        rm_dst[n_rm] = qt;
                        n_rm += 1;
                    }
                }
            }
            if !ok || n_rm == 0 || n_lit * 3 < w * 2 {
                continue;
            }
            let lim = cap.min(n - h_end);
            let mut cand = [0i32; 16];
            let mut em = 0usize;
            for step in 0..lim {
                let ht = history[h_end + step];
                let mut mapped = None;
                for r in 0..n_rm {
                    if rm_src[r] == ht {
                        mapped = Some(rm_dst[r]);
                        break;
                    }
                }
                if let Some(dst_tok) = mapped {
                    cand[em] = dst_tok;
                    em += 1;
                } else {
                    let mut freq = 0usize;
                    let fl = n.saturating_sub(2048);
                    for k in fl..n {
                        if history[k] == ht {
                            freq += 1;
                            if freq >= 2 {
                                break;
                            }
                        }
                    }
                    if freq >= 2 {
                        cand[em] = ht;
                        em += 1;
                    } else {
                        break;
                    }
                }
            }
            if em > best_len {
                best_len = em;
                best_buf[..em].copy_from_slice(&cand[..em]);
            }
        }
        if best_len >= min_baker {
            return Some(best_buf[..best_len].to_vec());
        }
    }
    None
}

pub fn sam_probe_with_dv(history: &[i32], anchor: i32, max_k: usize, in_edit: bool) -> Option<(Vec<i32>, bool)> {
    let n = history.len();
    if n < 8 || max_k < 2 {
        return None;
    }
    let c = history[n - 1];
    let b = history[n - 2];
    let mut best_pos: Option<usize> = None;
    let mut best_len = 0usize;
    let mut second_best_len = 0usize;
    let mut r1: Option<usize> = None;
    let mut r2: Option<usize> = None;
    let min_i = n.saturating_sub(65536).max(4);
    let mut i = n.saturating_sub(4);
    while i >= min_i {
        if history[i] == anchor && history[i - 1] == c && history[i - 2] == b {
            let mut mlen = 3usize;
            let lim = 64usize.min(i).min(n);
            while mlen < lim && history[i - mlen] == history[n - mlen] {
                mlen += 1;
            }
            if r1.is_none() {
                r1 = Some(i);
            } else if r2.is_none() {
                r2 = Some(i);
            }
            if mlen >= 4 {
                if mlen > best_len {
                    second_best_len = best_len;
                    best_len = mlen;
                    best_pos = Some(i);
                } else if mlen > second_best_len {
                    second_best_len = mlen;
                }
                if best_len >= 16 && r2.is_some() && second_best_len * 2 >= best_len {
                    break;
                }
            }
        }
        i -= 1;
    }
    if let (Some(p1), Some(p2)) = (r1, r2) {
        if !(best_len >= 16 && second_best_len * 2 < best_len) {
            let lim = max_k.saturating_sub(1).min(n.saturating_sub(p1 + 1)).min(n.saturating_sub(p2 + 1)).min(31);
            let mut dlen = 0usize;
            while dlen < lim && history[p1 + 1 + dlen] == history[p2 + 1 + dlen] {
                dlen += 1;
            }
            if dlen >= 1 {
                let take_d = dlen.min(31);
                let mut out = Vec::with_capacity(take_d + 1);
                out.push(anchor);
                out.extend_from_slice(&history[(p1 + 1)..(p1 + 1 + take_d)]);
                return Some((out, true));
            }
        }
    }
    if let Some(pos) = best_pos {
        if best_len >= 5 {
            let cap_k = if in_edit {
                if best_len >= 20 {
                    max_k
                } else if best_len >= 10 {
                    max_k.min(32)
                } else {
                    max_k.min(16)
                }
            } else if best_len >= 16 {
                max_k.min(32)
            } else if best_len >= 9 {
                max_k.min(24)
            } else if best_len >= 6 {
                max_k.min(12)
            } else {
                max_k.min(6)
            };
            let avail = (n - pos).min(cap_k);
            let take = if avail >= 256 {
                256
            } else if avail >= 128 {
                128
            } else if avail >= 64 {
                64
            } else if avail >= 32 {
                32
            } else if avail >= 20 {
                avail.min(24)
            } else if avail >= 16 {
                16
            } else if avail >= 12 {
                12
            } else if avail >= 8 {
                8
            } else {
                avail
            };
            if take >= 4 {
                let mut out = Vec::with_capacity(take);
                out.push(anchor);
                out.extend_from_slice(&history[(pos + 1)..(pos + take)]);
                return Some((out, best_len >= 9));
            }
        }
    }
    let scan_lo = n.saturating_sub(2048).max(16);
    let mut anc_pos: Vec<usize> = Vec::with_capacity(64);
    let mut jj = n.saturating_sub(4);
    while jj >= scan_lo {
        if history[jj] == anchor {
            anc_pos.push(jj);
            if anc_pos.len() >= 128 {
                break;
            }
        }
        if jj == 0 {
            break;
        }
        jj -= 1;
    }
    if anc_pos.len() >= 2 {
        let mut best_gap3_pos = 0usize;
        let mut best_gap3_len = 0usize;
        for g in 1..=24usize {
            if n <= g + 4 {
                break;
            }
            let p0 = history[n - g - 1];
            let p1 = history[n - g - 2];
            let p2 = history[n - g - 3];
            let mut g1: Option<usize> = None;
            let mut g2: Option<usize> = None;
            for &j in &anc_pos {
                let mut matched = false;
                let max_gj = 8usize.min(j.saturating_sub(3));
                for gj in 1..=max_gj {
                    if history[j - gj - 1] == p0 && history[j - gj - 2] == p1 && history[j - gj - 3] == p2 {
                        matched = true;
                        break;
                    }
                }
                if matched {
                    if g1.is_none() {
                        g1 = Some(j);
                    } else {
                        g2 = Some(j);
                        break;
                    }
                }
            }
            if let (Some(j1), Some(j2)) = (g1, g2) {
                let lim = max_k.saturating_sub(1).min(n.saturating_sub(j1 + 1)).min(n.saturating_sub(j2 + 1)).min(31);
                let mut dlen = 0usize;
                while dlen < lim && history[j1 + 1 + dlen] == history[j2 + 1 + dlen] {
                    dlen += 1;
                }
                if dlen > best_gap3_len {
                    best_gap3_len = dlen;
                    best_gap3_pos = j1;
                }
            }
        }
        if best_gap3_len >= 2 {
            let take_d = best_gap3_len.min(31);
            let mut out = Vec::with_capacity(take_d + 1);
            out.push(anchor);
            out.extend_from_slice(&history[(best_gap3_pos + 1)..(best_gap3_pos + 1 + take_d)]);
            return Some((out, true));
        }
        let mut best_gap_pos = 0usize;
        let mut best_gap_len = 0usize;
        for g in 1..=24usize {
            if n <= g + 3 {
                break;
            }
            let p0 = history[n - g - 1];
            let p1 = history[n - g - 2];
            let mut g1: Option<usize> = None;
            let mut g2: Option<usize> = None;
            for &j in &anc_pos {
                let mut matched = false;
                let max_gj = 8usize.min(j.saturating_sub(2));
                for gj in 1..=max_gj {
                    if history[j - gj - 1] == p0 && history[j - gj - 2] == p1 {
                        matched = true;
                        break;
                    }
                }
                if matched {
                    if g1.is_none() {
                        g1 = Some(j);
                    } else {
                        g2 = Some(j);
                        break;
                    }
                }
            }
            if let (Some(j1), Some(j2)) = (g1, g2) {
                let lim = max_k.saturating_sub(1).min(n.saturating_sub(j1 + 1)).min(n.saturating_sub(j2 + 1)).min(31);
                let mut dlen = 0usize;
                while dlen < lim && history[j1 + 1 + dlen] == history[j2 + 1 + dlen] {
                    dlen += 1;
                }
                if dlen > best_gap_len {
                    best_gap_len = dlen;
                    best_gap_pos = j1;
                }
            }
        }
        if best_gap_len >= 3 {
            let take_d = if !in_edit && best_gap_len >= 31 { 31 } else if !in_edit && best_gap_len >= 23 && best_gap_len < 31 { 23 } else { best_gap_len };
            let mut out = Vec::with_capacity(take_d + 1);
            out.push(anchor);
            out.extend_from_slice(&history[(best_gap_pos + 1)..(best_gap_pos + 1 + take_d)]);
            return Some((out, true));
        }
    }
    if let Some(baker) = baker_renaming_probe(history, &[anchor], max_k.saturating_sub(1)) {
        let mut out = Vec::with_capacity(baker.len() + 1);
        out.push(anchor);
        out.extend_from_slice(&baker);
        return Some((out, false));
    }
    None
}

pub fn ngram_draft_cfg(history: &[i32], anchor: i32, max_k: usize, in_edit: bool) -> Option<Vec<i32>> {
    sam_probe_with_dv(history, anchor, max_k, in_edit).map(|(v, _)| v)
}

pub fn ngram_draft_suffix(history: &[i32], extra: &[i32], max_k: usize) -> Option<(Vec<i32>, bool)> {
    let n = history.len();
    let el = extra.len();
    let vlen = n + el;
    if n < 12 || el == 0 || max_k < 2 || vlen < 6 {
        return None;
    }
    let at_v = |idx: usize| -> i32 {
        if idx < n { history[idx] } else { extra[idx - n] }
    };
    let a = at_v(vlen - 1);
    let c = at_v(vlen - 2);
    let b = at_v(vlen - 3);
    let mut best_pos: Option<usize> = None;
    let mut best_len = 0usize;
    let mut r1: Option<usize> = None;
    let mut r2: Option<usize> = None;
    let min_i = n.saturating_sub(32768).max(4);
    let mut i = n.saturating_sub(2);
    while i >= min_i {
        if history[i] == a && history[i - 1] == c && history[i - 2] == b {
            let mut mlen = 3usize;
            let lim = 32usize.min(i).min(vlen - 1);
            while mlen < lim && history[i - mlen] == at_v(vlen - 1 - mlen) {
                mlen += 1;
            }
            if r1.is_none() {
                r1 = Some(i);
            } else if r2.is_none() {
                r2 = Some(i);
            }
            if mlen > best_len {
                best_len = mlen;
                best_pos = Some(i);
                if mlen >= 12 && r2.is_some() {
                    break;
                }
            }
        }
        i -= 1;
    }
    if let (Some(p1), Some(p2)) = (r1, r2) {
        let lim = max_k.min(n.saturating_sub(p1 + 1)).min(n.saturating_sub(p2 + 1)).min(24);
        let mut dlen = 0usize;
        while dlen < lim && history[p1 + 1 + dlen] == history[p2 + 1 + dlen] {
            dlen += 1;
        }
        if dlen >= 1 {
            return Some((history[(p1 + 1)..(p1 + 1 + dlen)].to_vec(), true));
        }
    }
    if let Some(pos) = best_pos {
        if best_len >= 4 {
            let cap = if best_len >= 8 { max_k.min(16) } else { max_k.min(8) };
            let take = n.saturating_sub(pos + 1).min(cap);
            if take >= 2 {
                return Some((history[(pos + 1)..(pos + 1 + take)].to_vec(), false));
            }
        }
    }
    let scan_lo = n.saturating_sub(2048).max(16);
    let mut anc_pos: Vec<usize> = Vec::with_capacity(64);
    let mut jj = n.saturating_sub(2);
    while jj >= scan_lo {
        if history[jj] == a {
            anc_pos.push(jj);
            if anc_pos.len() >= 128 {
                break;
            }
        }
        if jj == 0 {
            break;
        }
        jj -= 1;
    }
    if anc_pos.len() >= 2 {
        let mut best_gap3_pos = 0usize;
        let mut best_gap3_len = 0usize;
        for g in 1..=24usize {
            if vlen <= g + 4 {
                break;
            }
            let p0 = at_v(vlen - 1 - g - 1);
            let p1 = at_v(vlen - 1 - g - 2);
            let p2 = at_v(vlen - 1 - g - 3);
            let mut g1: Option<usize> = None;
            let mut g2: Option<usize> = None;
            for &j in &anc_pos {
                let mut matched = false;
                let max_gj = 12usize.min(j.saturating_sub(3));
                for gj in 1..=max_gj {
                    if history[j - gj - 1] == p0 && history[j - gj - 2] == p1 && history[j - gj - 3] == p2 {
                        matched = true;
                        break;
                    }
                }
                if matched {
                    if g1.is_none() {
                        g1 = Some(j);
                    } else {
                        g2 = Some(j);
                        break;
                    }
                }
            }
            if let (Some(j1), Some(j2)) = (g1, g2) {
                let lim = max_k.min(n.saturating_sub(j1 + 1)).min(n.saturating_sub(j2 + 1)).min(16);
                let mut dlen = 0usize;
                while dlen < lim && history[j1 + 1 + dlen] == history[j2 + 1 + dlen] {
                    dlen += 1;
                }
                if dlen > best_gap3_len {
                    best_gap3_len = dlen;
                    best_gap3_pos = j1;
                }
            }
        }
        if best_gap3_len >= 1 {
            return Some((history[(best_gap3_pos + 1)..(best_gap3_pos + 1 + best_gap3_len)].to_vec(), true));
        }
        let mut best_gap_pos = 0usize;
        let mut best_gap_len = 0usize;
        for g in 1..=24usize {
            if vlen <= g + 3 {
                break;
            }
            let p0 = at_v(vlen - 1 - g - 1);
            let p1 = at_v(vlen - 1 - g - 2);
            let mut g1: Option<usize> = None;
            let mut g2: Option<usize> = None;
            for &j in &anc_pos {
                let mut matched = false;
                let max_gj = 8usize.min(j.saturating_sub(2));
                for gj in 1..=max_gj {
                    if history[j - gj - 1] == p0 && history[j - gj - 2] == p1 {
                        matched = true;
                        break;
                    }
                }
                if matched {
                    if g1.is_none() {
                        g1 = Some(j);
                    } else {
                        g2 = Some(j);
                        break;
                    }
                }
            }
            if let (Some(j1), Some(j2)) = (g1, g2) {
                let lim = max_k.min(n.saturating_sub(j1 + 1)).min(n.saturating_sub(j2 + 1)).min(16);
                let mut dlen = 0usize;
                while dlen < lim && history[j1 + 1 + dlen] == history[j2 + 1 + dlen] {
                    dlen += 1;
                }
                if dlen > best_gap_len {
                    best_gap_len = dlen;
                    best_gap_pos = j1;
                }
            }
        }
        if best_gap_len >= 2 {
            return Some((history[(best_gap_pos + 1)..(best_gap_pos + 1 + best_gap_len)].to_vec(), true));
        }
    }
    if let Some(baker) = baker_renaming_probe(history, extra, max_k) {
        return Some((baker, false));
    }
    None
}

pub fn sam_soft_prior_lookup(history: &[i32], extra: &[i32]) -> (i32, f32) {
    let n = history.len();
    let el = extra.len();
    let vlen = n + el;
    if n < 8 || vlen < 4 {
        return (-1, 0.0f32);
    }
    let at_v = |idx: usize| -> i32 {
        if idx < n { history[idx] } else { extra[idx - n] }
    };
    let scan_lo = n.saturating_sub(768);
    for &ord in &[4usize, 3usize, 2usize] {
        if vlen < ord {
            continue;
        }
        let mut q = [0i32; 4];
        for j in 0..ord {
            q[j] = at_v(vlen - ord + j);
        }
        let mut pred = -1i32;
        let mut hits = 0usize;
        let mut conflict = false;
        let mut i = n.saturating_sub(2);
        while i >= scan_lo + ord - 1 {
            if history[i] == q[ord - 1] && history[i - 1] == q[ord - 2] {
                let mut ok = true;
                for j in 0..(ord - 2) {
                    if history[i - (ord - 1) + j] != q[j] {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    let nxt = history[i + 1];
                    if pred < 0 {
                        pred = nxt;
                        hits = 1;
                    } else if pred == nxt {
                        hits += 1;
                    } else {
                        conflict = true;
                        break;
                    }
                }
            }
            if i == 0 {
                break;
            }
            i -= 1;
        }
        if !conflict && pred >= 0 && (ord >= 3 || hits >= 2) {
            let boost = if ord == 4 {
                if hits >= 2 { 2.4f32 } else { 1.7f32 }
            } else if ord == 3 {
                if hits >= 2 { 1.8f32 } else { 1.2f32 }
            } else if hits >= 4 {
                1.35f32
            } else {
                0.95f32
            };
            return (pred, boost);
        }
    }
    (-1, 0.0f32)
}

#[repr(C)]
pub struct RadSamSpTable {
    pub keys: [u64; 512],
    pub toks: [i32; 512],
    pub boosts: [f32; 512],
    pub scale: f32,
    pub pad: i32,
}

#[repr(C)]
pub struct RadMarkovB1State {
    pub cur_tok: i32,
    pub cur_sp_tok: i32,
    pub cur_sp_boost: f32,
    pub sp_ctx_len: i32,
    pub sp_ctx: [i32; 4],
    pub out_tok: [i32; 8],
    pub out_val: [f32; 8],
    pub out_sum: [f32; 8],
    pub out_alt_id: [i32; 8],
    pub out_alt_val: [f32; 8],
}

#[repr(C)]
pub struct RadMarkovMultiState {
    pub cur_tok: [i32; 8],
    pub cur_sp_tok: [i32; 8],
    pub cur_sp_boost: [f32; 8],
    pub sp_ctx_len: [i32; 8],
    pub sp_ctx: [[i32; 4]; 8],
    pub out_tok: [[i32; 8]; 8],
}

fn sp_hash_gram(order: i32, t0: i32, t1: i32, t2: i32, t3: i32) -> u64 {
    let mut h: u64 = 14695981039346656037u64 ^ ((order as u64).wrapping_mul(0x9E3779B97F4A7C15u64));
    if order >= 4 {
        h ^= (t0 as u32) as u64;
        h = h.wrapping_mul(1099511628211u64);
    }
    if order >= 3 {
        h ^= (t1 as u32) as u64;
        h = h.wrapping_mul(1099511628211u64);
    }
    h ^= (t2 as u32) as u64;
    h = h.wrapping_mul(1099511628211u64);
    h ^= (t3 as u32) as u64;
    h = h.wrapping_mul(1099511628211u64);
    if h == 0 { 1 } else { h }
}

pub fn build_sam_sp_table(out: &mut RadSamSpTable, history: &[i32]) {
    out.keys.fill(0u64);
    out.toks.fill(0i32);
    out.boosts.fill(0.0f32);
    out.pad = 0;
    let n = history.len();
    if n < 8 {
        out.scale = 0.0f32;
        return;
    }
    out.scale = 1.0f32;
    let mut cnt = [0u8; 512];
    let mut insert_gram = |order: i32, a: i32, b: i32, c: i32, d: i32, nxt: i32| {
        let k = sp_hash_gram(order, a, b, c, d);
        let base = (k & 511u64) as usize;
        let mut slot = base;
        for p in 0..4usize {
            let idx = (base + p) & 511;
            if out.keys[idx] == 0u64 || out.keys[idx] == k {
                slot = idx;
                break;
            }
        }
        if out.keys[slot] == k {
            if out.toks[slot] == nxt {
                if cnt[slot] < 250 {
                    cnt[slot] += 1;
                }
            } else if cnt[slot] > 1 {
                cnt[slot] -= 1;
            } else {
                out.toks[slot] = nxt;
                cnt[slot] = 0;
            }
        } else {
            out.keys[slot] = k;
            out.toks[slot] = nxt;
            cnt[slot] = 1;
        }
        let cv = cnt[slot];
        out.boosts[slot] = if order == 4 {
            if cv >= 2 { 2.4f32 } else if cv == 1 { 1.7f32 } else { 0.0f32 }
        } else if order == 3 {
            if cv >= 2 { 1.8f32 } else if cv == 1 { 1.2f32 } else { 0.0f32 }
        } else if cv >= 4 {
            1.35f32
        } else if cv >= 2 {
            0.95f32
        } else {
            0.0f32
        };
    };
    let start_i = n.saturating_sub(768).max(1);
    for i in start_i..(n - 1) {
        let nxt = history[i + 1];
        let t3 = history[i];
        let t2 = history[i - 1];
        insert_gram(2, 0, 0, t2, t3, nxt);
        if i >= 2 {
            insert_gram(3, 0, history[i - 2], t2, t3, nxt);
        }
        if i >= 3 {
            insert_gram(4, history[i - 3], history[i - 2], t2, t3, nxt);
        }
    }
}

pub fn init_sp_ctx(history: &[i32], extra: &[i32]) -> ([i32; 4], i32) {
    let n = history.len();
    let vlen = n + extra.len();
    let cn = vlen.min(4);
    let mut ctx = [-1i32; 4];
    for i in 0..cn {
        let idx = vlen - cn + i;
        ctx[i] = if idx < n { history[idx] } else { extra[idx - n] };
    }
    (ctx, cn as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ngram_draft_matches_repeated_suffix() {
        let mut h: Vec<i32> = (1..40).collect();
        h.extend_from_slice(&[2, 3, 4, 5, 6, 7, 8, 9]);
        let d = ngram_draft_cfg(&h, 10, 32, false).expect("should match");
        assert_eq!(d.len(), 16);
        assert_eq!(&d[..5], &[10, 11, 12, 13, 14]);
    }
}
