use anyhow::Result;
use rad_cuda::comm::Tp2Comm;
use rad_cuda::{CudaBuf, CudaFail, CudaPinnedBuf};
use crate::config::DeepseekV41Config;
use crate::cuda_ops;
use crate::engine::{MAX_DEC_PREFILL, MAX_KV_SLOTS, SW_DEC_TOTAL_RING};
use crate::safetensors::SafetensorsIndex;
use crate::weights::{
    f16_to_f32, load_f16_bytes_replicated_opt, load_i8_row_shard, load_raw_buf_replicated,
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
        let mut main_proj = Exl3Linear::load_replicated(idx.as_deref_mut(), "mtp.0.main_proj", comm)?;
        main_proj.is_mtp = true;
        main_proj.is_mtp_main = true;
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
        let (markov_head_i8, markov_head_scale) = load_i8_row_shard(
            idx.as_deref_mut(),
            &head_name,
            m_rank,
            comm,
        )?;
        let mut layers = Vec::with_capacity(n_mtp);
        let mut kv_caches = Vec::with_capacity(n_mtp);
        let mtp_mxfp8_mode: i32 = std::env::var("RAD_MTP_MXFP8")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
            .unwrap_or(0)
            .clamp(0, 3);
        for i in 0..n_mtp {
            let mut lw = LayerWeights::load_prefix(
                idx.as_deref_mut(),
                cfg,
                &format!("mtp.{i}"),
                tc.dspark_n_routed_experts,
                comm,
            )?;
            lw.mark_mtp();
            if mtp_mxfp8_mode == 0 {
                lw.drop_mxfp8_prefill_weights(true)?;
            } else {
                lw.swizzle_mxfp8_mtp_inplace(mtp_mxfp8_mode >= 2)?;
            }
            layers.push(lw);
            kv_caches.push(MtpKvCache {
                k_cache: CudaBuf::new(SW_DEC_TOTAL_RING * tc.head_dim * 2).map_err(CudaFail)?,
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
            markov_head_i8,
            markov_head_scale,
            markov_head_l2,
            d_base_top2,
            conf_head,
            conf_mk_bias,
            d_conf_base: CudaPinnedBuf::new(64 * 4).map_err(CudaFail)?,
            layers,
            kv_caches,
            d_taps_f16: CudaBuf::new(MAX_DEC_PREFILL * 3 * d * 2).map_err(CudaFail)?,
            d_main_proj: CudaBuf::new(MAX_DEC_PREFILL * d * 2).map_err(CudaFail)?,
            d_main_x: CudaBuf::new(MAX_DEC_PREFILL * d * 2).map_err(CudaFail)?,
            d_logits_row: CudaBuf::new(vocab_local * 2).map_err(CudaFail)?,
            d_hfd_f,
            d_hfd_b,
            d_hfd_act,
            d_sl_ids: CudaBuf::new(64 * 1024 * 4).map_err(CudaFail)?,
            d_sl_scores: CudaBuf::new(64 * 1024 * 4).map_err(CudaFail)?,
            d_mk_state: CudaPinnedBuf::new(1024).map_err(CudaFail)?,
            d_mk_cand_loc: CudaBuf::new(128).map_err(CudaFail)?,
            d_mk_cand_peer: CudaBuf::new(128).map_err(CudaFail)?,
            d_sam_sp_table: CudaPinnedBuf::new(8 * std::mem::size_of::<RadSamSpTable>() + 256).map_err(CudaFail)?,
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
            return None;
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
                return Some((out, in_edit && best_len >= 12));
            }
        }
    }
    let scan_lo = n.saturating_sub(2048).max(4);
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
            if n <= g + 3 {
                break;
            }
            let p0 = history[n - g];
            let p1 = history[n - g - 1];
            let p2 = history[n - g - 2];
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
            if n <= g + 2 {
                break;
            }
            let p0 = history[n - g];
            let p1 = history[n - g - 1];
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
        return None;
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
    let scan_lo = n.saturating_sub(2048).max(4);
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

#[derive(Clone, Copy)]
struct SamEntry {
    pos: [i32; 4],
    next_idx: u8,
    hits: u8,
}

impl Default for SamEntry {
    fn default() -> Self {
        Self {
            pos: [-1; 4],
            next_idx: 0,
            hits: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct Lit2Entry {
    pos: [i32; 8],
    next_idx: u8,
    hits: u8,
}

impl Default for Lit2Entry {
    fn default() -> Self {
        Self {
            pos: [-1; 8],
            next_idx: 0,
            hits: 0,
        }
    }
}

pub fn build_tok_succ(tok: &tokenizers::Tokenizer, vocab_size: usize) -> Vec<i32> {
    let mut succ = vec![-1i32; vocab_size];
    let vocab = tok.get_vocab(false);
    for (s, &id_u32) in &vocab {
        let id = id_u32 as usize;
        if id >= vocab_size || s.is_empty() || s.len() > 16 {
            continue;
        }
        let bytes = s.as_bytes();
        let mut d_start = bytes.len();
        while d_start > 0 && bytes[d_start - 1].is_ascii_digit() {
            d_start -= 1;
        }
        let d_len = bytes.len() - d_start;
        if d_len == 0 || d_len > 4 {
            continue;
        }
        let prefix = &s[..d_start];
        if prefix.chars().any(|c| c.is_control() || c == '\n' || c == '\r' || c == '\t') {
            continue;
        }
        let digits = &s[d_start..];
        let Ok(val) = digits.parse::<u32>() else {
            continue;
        };
        let next_digits = if d_len > 1 && digits.starts_with('0') {
            let cap = 10u32.pow(d_len as u32);
            if val + 1 < cap {
                format!("{:0width$}", val + 1, width = d_len)
            } else {
                continue;
            }
        } else if d_len == 1 {
            if val < 9 {
                format!("{}", val + 1)
            } else if !prefix.is_empty() {
                format!("{}", val + 1)
            } else {
                continue;
            }
        } else {
            format!("{}", val + 1)
        };
        let next_key = format!("{prefix}{next_digits}");
        if let Some(&nid_u32) = vocab.get(&next_key) {
            let nid = nid_u32 as usize;
            if nid < vocab_size && nid != id {
                succ[id] = nid as i32;
            }
        }
    }
    succ
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TokSeq {
    pub ids: [i32; 4],
    pub len: u8,
}

impl TokSeq {
    pub const EMPTY: Self = Self {
        ids: [-1; 4],
        len: 0,
    };

    #[inline]
    pub fn one(id: i32) -> Self {
        Self {
            ids: [id, -1, -1, -1],
            len: 1,
        }
    }

    #[inline]
    pub fn from_slice(sl: &[i32]) -> Self {
        let mut ids = [-1i32; 4];
        let n = sl.len().min(4);
        for i in 0..n {
            ids[i] = sl[i];
        }
        Self { ids, len: n as u8 }
    }
}

pub const VARIANT_SLOTS: usize = 16;

pub type VariantRow = [TokSeq; VARIANT_SLOTS];

#[derive(Clone, Copy)]
struct BakerRule {
    src: TokSeq,
    dst: TokSeq,
}

impl Default for BakerRule {
    fn default() -> Self {
        Self {
            src: TokSeq::EMPTY,
            dst: TokSeq::EMPTY,
        }
    }
}

pub fn build_tok_case_variants(
    tok: &tokenizers::Tokenizer,
    vocab_size: usize,
) -> (Vec<VariantRow>, std::collections::HashMap<TokSeq, VariantRow>) {
    let mut variants = vec![[TokSeq::EMPTY; VARIANT_SLOTS]; vocab_size];
    let mut seq_variants: std::collections::HashMap<TokSeq, VariantRow> = std::collections::HashMap::new();
    let mut seq_best_score: std::collections::HashMap<TokSeq, u16> = std::collections::HashMap::new();
    let mut best_score = vec![0u16; vocab_size];
    let vocab = tok.get_vocab(false);
    let sp = if vocab.contains_key("\u{0120}the") || vocab.contains_key("\u{0120}a") {
        "\u{0120}"
    } else {
        " "
    };
    let mut seen = std::collections::HashSet::<String>::with_capacity(vocab.len() / 2);
    for (s, &id_u32) in &vocab {
        let id = id_u32 as usize;
        if id >= vocab_size || s.is_empty() {
            continue;
        }
        let body = if let Some(rest) = s.strip_prefix(sp) {
            rest
        } else {
            s.as_str()
        };
        if body.len() < 2 || body.len() > 24 || !body.is_ascii() {
            continue;
        }
        let bb = body.as_bytes();
        let all_lo = bb.iter().all(|b| b.is_ascii_lowercase());
        let is_title = bb[0].is_ascii_uppercase() && bb[1..].iter().all(|b| b.is_ascii_lowercase());
        if !all_lo && !is_title {
            continue;
        }
        let lower = body.to_ascii_lowercase();
        if !seen.insert(lower.clone()) {
            continue;
        }
        let mut title_b = lower.as_bytes().to_vec();
        title_b[0] = title_b[0].to_ascii_uppercase();
        let title = unsafe { String::from_utf8_unchecked(title_b) };
        let sp_lower = format!("{sp}{lower}");
        let sp_title = format!("{sp}{title}");
        let can_plural = lower.len() >= 3 && !lower.ends_with('s');
        let pl_lower = if can_plural { format!("{lower}s") } else { String::new() };
        let pl_title = if can_plural { format!("{title}s") } else { String::new() };
        let sp_pl_lower = if can_plural { format!("{sp}{pl_lower}") } else { String::new() };
        let sp_pl_title = if can_plural { format!("{sp}{pl_title}") } else { String::new() };
        let us_lower = format!("_{lower}");
        let us_pl_lower = if can_plural { format!("_{pl_lower}") } else { String::new() };
        let lp_lower = format!("({lower}");
        let lb_lower = format!("[{lower}");
        let lc_lower = format!("{{{lower}");
        let sl_lower = format!("/{lower}");
        let sl_pl_lower = if can_plural { format!("/{pl_lower}") } else { String::new() };
        let lp_pl_lower = if can_plural { format!("({pl_lower}") } else { String::new() };
        let keys = [
            lower.as_str(),
            title.as_str(),
            sp_lower.as_str(),
            sp_title.as_str(),
            pl_lower.as_str(),
            pl_title.as_str(),
            sp_pl_lower.as_str(),
            sp_pl_title.as_str(),
            us_lower.as_str(),
            us_pl_lower.as_str(),
            lp_lower.as_str(),
            lb_lower.as_str(),
            lc_lower.as_str(),
            sl_lower.as_str(),
            sl_pl_lower.as_str(),
            lp_pl_lower.as_str(),
        ];
        let mut row = [TokSeq::EMPTY; VARIANT_SLOTS];
        let mut single_cnt = 0u16;
        let mut total_cnt = 0u16;
        for (slot, k) in keys.iter().enumerate() {
            if k.is_empty() {
                continue;
            }
            if let Some(&vid_u32) = vocab.get(*k) {
                let vid = vid_u32 as usize;
                if vid < vocab_size {
                    row[slot] = TokSeq::one(vid as i32);
                    if slot < 8 {
                        single_cnt += 1;
                    }
                    total_cnt += 1;
                }
            }
        }
        if single_cnt >= 2 {
            let plain_sp_lo = format!(" {lower}");
            let plain_sp_ti = format!(" {title}");
            let plain_sp_pl_lo = if can_plural { format!(" {pl_lower}") } else { String::new() };
            let plain_sp_pl_ti = if can_plural { format!(" {pl_title}") } else { String::new() };
            let plain_keys = [
                lower.as_str(),
                title.as_str(),
                plain_sp_lo.as_str(),
                plain_sp_ti.as_str(),
                pl_lower.as_str(),
                pl_title.as_str(),
                plain_sp_pl_lo.as_str(),
                plain_sp_pl_ti.as_str(),
                us_lower.as_str(),
                us_pl_lower.as_str(),
                lp_lower.as_str(),
                lb_lower.as_str(),
                lc_lower.as_str(),
                sl_lower.as_str(),
                sl_pl_lower.as_str(),
                lp_pl_lower.as_str(),
            ];
            for (slot, pk) in plain_keys.iter().enumerate() {
                if row[slot].len > 0 || pk.is_empty() {
                    continue;
                }
                if let Ok(enc) = tok.encode(*pk, false) {
                    let ids = enc.get_ids();
                    if ids.len() >= 2
                        && ids.len() <= 4
                        && ids.iter().all(|&x| (x as usize) < vocab_size)
                    {
                        if let Ok(dec) = tok.decode(ids, false) {
                            if dec == *pk {
                                let mut arr = [-1i32; 4];
                                for (k, &x) in ids.iter().enumerate() {
                                    arr[k] = x as i32;
                                }
                                row[slot] = TokSeq {
                                    ids: arr,
                                    len: ids.len() as u8,
                                };
                                total_cnt += 1;
                            }
                        }
                    }
                }
            }
            let score = (single_cnt << 5) | total_cnt;
            for &seq in &row {
                if seq.len == 1 {
                    let vid = seq.ids[0] as usize;
                    if score > best_score[vid] {
                        best_score[vid] = score;
                        variants[vid] = row;
                    }
                } else if seq.len >= 2 {
                    let prev = seq_best_score.get(&seq).copied().unwrap_or(0);
                    if score > prev {
                        seq_best_score.insert(seq, score);
                        seq_variants.insert(seq, row);
                    }
                }
            }
        }
    }
    (variants, seq_variants)
}

fn extend_diff_verified(
    hist: &[i32],
    hist_end: usize,
    p_recent: usize,
    p_older: usize,
    lim: usize,
    tok_succ: &[i32],
) -> Vec<i32> {
    let mut out = Vec::with_capacity(lim.min(32));
    let max_d = lim
        .min(hist_end.saturating_sub(p_recent + 1))
        .min(hist_end.saturating_sub(p_older + 1));
    let mut d = 0usize;
    while d < max_d {
        let b = hist[p_recent + 1 + d];
        let a = hist[p_older + 1 + d];
        if a == b {
            out.push(b);
            d += 1;
            continue;
        }
        if a >= 0
            && b >= 0
            && (a as usize) < tok_succ.len()
            && (b as usize) < tok_succ.len()
            && tok_succ[a as usize] == b
        {
            let nxt = tok_succ[b as usize];
            let post_match = if p_recent + 3 + d < hist_end && p_older + 3 + d < hist_end {
                hist[p_recent + 2 + d] == hist[p_older + 2 + d]
                    && hist[p_recent + 3 + d] == hist[p_older + 3 + d]
            } else if p_recent + 2 + d < hist_end && p_older + 2 + d < hist_end {
                hist[p_recent + 2 + d] == hist[p_older + 2 + d]
            } else {
                d >= 1
            };
            if nxt >= 0 && post_match {
                out.push(nxt);
                d += 1;
                continue;
            }
        }
        break;
    }
    out
}

#[derive(Clone, Default)]
pub struct SkeletonSam {
    hist: Vec<i32>,
    index4: std::collections::HashMap<u64, SamEntry>,
    index3: std::collections::HashMap<u64, SamEntry>,
    index_gap: std::collections::HashMap<u64, SamEntry>,
    tok_freq: std::collections::HashMap<i32, u32>,
    index_lit2: std::collections::HashMap<u64, Lit2Entry>,
    last_match_end: std::cell::Cell<usize>,
    tok_succ: std::sync::Arc<Vec<i32>>,
    tok_variants: std::sync::Arc<Vec<VariantRow>>,
    tok_seq_variants: std::sync::Arc<std::collections::HashMap<TokSeq, VariantRow>>,
}

impl SkeletonSam {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_tok_succ(tok_succ: std::sync::Arc<Vec<i32>>) -> Self {
        Self {
            tok_succ,
            ..Self::default()
        }
    }

    pub fn with_tables(
        tok_succ: std::sync::Arc<Vec<i32>>,
        tok_variants: std::sync::Arc<Vec<VariantRow>>,
        tok_seq_variants: std::sync::Arc<std::collections::HashMap<TokSeq, VariantRow>>,
    ) -> Self {
        Self {
            tok_succ,
            tok_variants,
            tok_seq_variants,
            ..Self::default()
        }
    }

    #[inline]
    fn lookup_variant_row(&self, seq: TokSeq) -> Option<VariantRow> {
        if seq.len == 1 {
            let t0 = seq.ids[0];
            if t0 >= 0 && (t0 as usize) < self.tok_variants.len() {
                let row = self.tok_variants[t0 as usize];
                if row.iter().any(|&p| p.len > 0) {
                    return Some(row);
                }
            }
        } else if seq.len >= 2 {
            if let Some(&row) = self.tok_seq_variants.get(&seq) {
                return Some(row);
            }
        }
        None
    }

    #[inline]
    fn same_variant_rows(&self, src: TokSeq, dst: TokSeq) -> Option<(VariantRow, VariantRow)> {
        if src == dst || src.len == 0 || dst.len == 0 {
            return None;
        }
        let sv = self.lookup_variant_row(src)?;
        let dv = self.lookup_variant_row(dst)?;
        for s in 0..VARIANT_SLOTS {
            if sv[s] == src && dv[s] == dst {
                return Some((sv, dv));
            }
        }
        None
    }

    fn expand_baker_variants(
        &self,
        rules: &mut [BakerRule; 40],
        n_rm: &mut usize,
        src: TokSeq,
        dst: TokSeq,
    ) -> bool {
        let (Some(sv), Some(dv)) = (
            self.lookup_variant_row(src),
            self.lookup_variant_row(dst),
        ) else {
            return false;
        };
        let mut h_slot = VARIANT_SLOTS;
        let mut q_slot = VARIANT_SLOTS;
        for s in 0..VARIANT_SLOTS {
            if sv[s] == src {
                h_slot = s;
            }
            if dv[s] == dst {
                q_slot = s;
            }
        }
        if h_slot >= VARIANT_SLOTS || h_slot != q_slot {
            return false;
        }
        for s in 0..VARIANT_SLOTS {
            if s == h_slot || *n_rm >= 40 {
                continue;
            }
            let vs = sv[s];
            let vd = dv[s];
            if vs.len == 0 || vd.len == 0 || vs == vd {
                continue;
            }
            let mut clash = false;
            for r in 0..*n_rm {
                if rules[r].src == vs || rules[r].dst == vd {
                    clash = true;
                    break;
                }
            }
            if !clash {
                rules[*n_rm] = BakerRule { src: vs, dst: vd };
                *n_rm += 1;
            }
        }
        true
    }

    pub fn reset(&mut self) {
        self.hist.clear();
        self.index4.clear();
        self.index3.clear();
        self.index_gap.clear();
        self.tok_freq.clear();
        self.index_lit2.clear();
        self.last_match_end.set(0);
    }

    #[inline]
    fn hash4(a: i32, b: i32, c: i32, d: i32) -> u64 {
        let mut h: u64 = 14695981039346656037u64;
        for &v in &[a, b, c, d] {
            h ^= (v as u32) as u64;
            h = h.wrapping_mul(1099511628211u64);
        }
        h
    }

    #[inline]
    fn hash3(a: i32, b: i32, c: i32) -> u64 {
        let mut h: u64 = 14695981039346656037u64;
        for &v in &[a, b, c] {
            h ^= (v as u32) as u64;
            h = h.wrapping_mul(1099511628211u64);
        }
        h
    }

    pub fn feed(&mut self, tokens: &[i32]) {
        if tokens.is_empty() {
            return;
        }
        self.hist.reserve(tokens.len());
        let gap_start = tokens.len().saturating_sub(4096);
        for (i, &t) in tokens.iter().enumerate() {
            self.feed_one(t, i >= gap_start);
        }
    }

    pub fn sync_to_history(&mut self, history: &[i32]) {
        let cur = self.hist.len();
        if cur <= history.len()
            && (cur == 0
                || (self.hist[0] == history[0]
                    && self.hist[cur - 1] == history[cur - 1]
                    && (cur < 4 || self.hist[cur - 4..cur] == history[cur - 4..cur])))
        {
            if cur < history.len() {
                let tail = &history[cur..];
                let gap_start = tail.len().saturating_sub(4096);
                for (i, &t) in tail.iter().enumerate() {
                    self.feed_one(t, i >= gap_start);
                }
            }
        } else {
            self.reset();
            self.feed(history);
        }
    }

    pub fn feed_one(&mut self, tok: i32, index_gap: bool) {
        let pos = self.hist.len();
        self.hist.push(tok);
        let freq = self.tok_freq.entry(tok).or_insert(0);
        *freq = freq.saturating_add(1);
        let pos_i32 = pos as i32;
        if pos >= 2 {
            let k3 = Self::hash3(self.hist[pos - 2], self.hist[pos - 1], self.hist[pos]);
            let e3 = self.index3.entry(k3).or_default();
            e3.pos[(e3.next_idx & 3) as usize] = pos_i32;
            e3.next_idx = (e3.next_idx + 1) & 3;
            if e3.hits < 255 {
                e3.hits += 1;
            }
        }
        if pos >= 3 {
            let k4 = Self::hash4(
                self.hist[pos - 3],
                self.hist[pos - 2],
                self.hist[pos - 1],
                self.hist[pos],
            );
            let e4 = self.index4.entry(k4).or_default();
            e4.pos[(e4.next_idx & 3) as usize] = pos_i32;
            e4.next_idx = (e4.next_idx + 1) & 3;
            if e4.hits < 255 {
                e4.hits += 1;
            }
        }
        if index_gap && pos >= 1 {
            let prev_t = self.hist[pos - 1];
            let kl2 = (((prev_t as u32) as u64) << 32) | ((tok as u32) as u64);
            let el2 = self.index_lit2.entry(kl2).or_default();
            el2.pos[(el2.next_idx & 7) as usize] = pos_i32;
            el2.next_idx = (el2.next_idx + 1) & 7;
            if el2.hits < 255 {
                el2.hits += 1;
            }
        }
        if index_gap && pos >= 4 {
            for g in 1..=12usize {
                if pos < g + 3 {
                    break;
                }
                let kg = Self::hash4(
                    self.hist[pos - g - 3],
                    self.hist[pos - g - 2],
                    self.hist[pos - g - 1],
                    self.hist[pos],
                );
                let eg = self.index_gap.entry(kg).or_default();
                let last_s = ((eg.next_idx + 3) & 3) as usize;
                if !(eg.hits > 0 && eg.pos[last_s] == pos_i32) {
                    eg.pos[(eg.next_idx & 3) as usize] = pos_i32;
                    eg.next_idx = (eg.next_idx + 1) & 3;
                    if eg.hits < 255 {
                        eg.hits += 1;
                    }
                }
            }
        }
    }

    pub fn probe_extra(
        &self,
        extra: &[i32],
        max_k: usize,
        min_match_len: usize,
    ) -> Option<(Vec<i32>, usize, bool)> {
        self.probe_extra_streak(extra, max_k, min_match_len, false)
    }

    pub fn probe_extra_streak(
        &self,
        extra: &[i32],
        max_k: usize,
        min_match_len: usize,
        in_streak: bool,
    ) -> Option<(Vec<i32>, usize, bool)> {
        let n = self.hist.len();
        let extra_len = extra.len();
        let vlen = n + extra_len;
        if vlen < 8 || max_k == 0 {
            return None;
        }
        let at_v = |idx: usize| -> i32 {
            if idx < n {
                self.hist[idx]
            } else {
                extra[idx - n]
            }
        };
        let vtail = vlen - 1;
        let stop_p = if extra_len == 0 {
            n.saturating_sub(2)
        } else {
            n.saturating_sub(1)
        };
        let hist_end = if extra_len == 0 {
            n.saturating_sub(1)
        } else {
            n
        };

        let mut best_pos: i32 = -1;
        let mut prev_pos: i32 = -1;
        let mut best_len: usize = 0;
        let mut exact_multi_hit = false;

        let key4 = Self::hash4(
            at_v(vtail - 3),
            at_v(vtail - 2),
            at_v(vtail - 1),
            at_v(vtail),
        );
        if let Some(ent4) = self.index4.get(&key4) {
            let mut cand_p = [0i32; 4];
            let mut cand_l = [0usize; 4];
            let mut nc = 0usize;
            for &p_i in &ent4.pos {
                if p_i < 3 || (p_i as usize) >= stop_p {
                    continue;
                }
                let p = p_i as usize;
                if self.hist[p] != at_v(vtail)
                    || self.hist[p - 1] != at_v(vtail - 1)
                    || self.hist[p - 2] != at_v(vtail - 2)
                    || self.hist[p - 3] != at_v(vtail - 3)
                {
                    continue;
                }
                let mut mlen = 4usize;
                while mlen < 64 && p >= mlen && vtail >= mlen && self.hist[p - mlen] == at_v(vtail - mlen) {
                    mlen += 1;
                }
                let mut dup = false;
                for c in 0..nc {
                    if cand_p[c] == p_i {
                        dup = true;
                        break;
                    }
                }
                if !dup {
                    cand_p[nc] = p_i;
                    cand_l[nc] = mlen;
                    nc += 1;
                }
            }
            let cursor = self.last_match_end.get();
            let near_cur = |p_i: i32| -> bool {
                cursor > 0 && p_i > 0 && (p_i as usize) > cursor && (p_i as usize) <= cursor + 64
            };
            for c in 0..nc {
                let better = if cand_l[c] > best_len {
                    true
                } else if cand_l[c] == best_len {
                    let c_near = near_cur(cand_p[c]);
                    let b_near = best_pos >= 0 && near_cur(best_pos);
                    if c_near != b_near {
                        c_near
                    } else if c_near && b_near {
                        cand_p[c] < best_pos
                    } else {
                        cand_p[c] > best_pos
                    }
                } else {
                    false
                };
                if better {
                    best_len = cand_l[c];
                    best_pos = cand_p[c];
                }
            }
            if nc >= 2 {
                let mut second_best_len = 0usize;
                for c in 0..nc {
                    if cand_p[c] == best_pos {
                        continue;
                    }
                    if cand_l[c] > second_best_len {
                        second_best_len = cand_l[c];
                    }
                    if cand_p[c] > prev_pos {
                        prev_pos = cand_p[c];
                    }
                }
                if prev_pos >= 0 && !(best_len >= 16 && second_best_len * 2 < best_len) {
                    exact_multi_hit = true;
                }
            }
        }
        if best_pos < 0 && min_match_len <= 3 {
            let key3 = Self::hash3(at_v(vtail - 2), at_v(vtail - 1), at_v(vtail));
            if let Some(ent3) = self.index3.get(&key3) {
                if ent3.hits >= 2 {
                    let mut recent1 = -1i32;
                    for &p_i in &ent3.pos {
                        if p_i < 2 || (p_i as usize) >= stop_p {
                            continue;
                        }
                        let p = p_i as usize;
                        if self.hist[p] != at_v(vtail)
                            || self.hist[p - 1] != at_v(vtail - 1)
                            || self.hist[p - 2] != at_v(vtail - 2)
                        {
                            continue;
                        }
                        if p_i > recent1 {
                            recent1 = p_i;
                        }
                    }
                    if recent1 >= 0 {
                        best_pos = recent1;
                        best_len = 3;
                    }
                }
            }
        }
        let mut short_dv: Option<(Vec<i32>, usize)> = None;
        let mut weak_single: Option<(Vec<i32>, usize)> = None;
        let mut exact_div_zero = false;
        if best_pos >= 0 && best_len >= min_match_len {
            let bp = best_pos as usize;
            if exact_multi_hit && prev_pos >= 0 {
                let pp = prev_pos as usize;
                let (p_rec, p_old) = if bp >= pp { (bp, pp) } else { (pp, bp) };
                let out = extend_diff_verified(&self.hist, hist_end, p_rec, p_old, max_k, &self.tok_succ);
                if out.len() >= 6 {
                    if extra_len <= 1 {
                        self.last_match_end.set(bp + out.len());
                    }
                    return Some((out, best_len.max(6), true));
                }
                if !out.is_empty() {
                    short_dv = Some((out, best_len.max(6)));
                } else {
                    exact_div_zero = true;
                }
            } else {
                let promote = best_len >= 16 || (in_streak && best_len >= 10);
                let safe_cap = if best_len >= 16 {
                    max_k
                } else if promote {
                    max_k.min(16)
                } else if best_len <= 4 {
                    max_k.min(2)
                } else if best_len == 5 {
                    max_k.min(4)
                } else if best_len <= 7 {
                    max_k.min(best_len + 2)
                } else if best_len <= 11 {
                    max_k.min(12)
                } else {
                    max_k.min(16)
                };
                let avail = safe_cap.min(hist_end.saturating_sub(bp + 1));
                if avail > 0 {
                    let v = self.hist[bp + 1..bp + 1 + avail].to_vec();
                    if promote {
                        if extra_len <= 1 {
                            self.last_match_end.set(bp + avail);
                        }
                        return Some((v, best_len, true));
                    }
                    weak_single = Some((v, best_len));
                }
            }
        }

        if short_dv.is_none() && !exact_div_zero && !self.index_gap.is_empty() {
            let mut best_gap_out: Vec<i32> = Vec::new();
            let min_gap_out = if extra_len > 0 { 1usize } else { 2usize };
            for g in 1..=12usize {
                if vtail < g + 3 {
                    break;
                }
                let pa = at_v(vtail - g - 3);
                let pb = at_v(vtail - g - 2);
                let pc = at_v(vtail - g - 1);
                let pd = at_v(vtail);
                let kg = Self::hash4(pa, pb, pc, pd);
                let Some(ent) = self.index_gap.get(&kg) else {
                    continue;
                };
                if ent.hits < 2 {
                    continue;
                }
                let g_lo = g.saturating_sub(4).max(1);
                let g_hi = (g + 4).min(12);
                let mut r1 = -1i32;
                let mut r2 = -1i32;
                for &p_i in &ent.pos {
                    if p_i < 4 || (p_i as usize) >= stop_p {
                        continue;
                    }
                    let pu = p_i as usize;
                    if self.hist[pu] != pd {
                        continue;
                    }
                    let mut gap_ok = false;
                    for gp in g_lo..=g_hi {
                        if pu >= gp + 3
                            && self.hist[pu - gp - 3] == pa
                            && self.hist[pu - gp - 2] == pb
                            && self.hist[pu - gp - 1] == pc
                        {
                            gap_ok = true;
                            break;
                        }
                    }
                    if !gap_ok {
                        continue;
                    }
                    if p_i == r1 || p_i == r2 {
                        continue;
                    }
                    if p_i > r1 {
                        r2 = r1;
                        r1 = p_i;
                    } else if p_i > r2 {
                        r2 = p_i;
                    }
                }
                if r1 >= 0 && r2 >= 0 {
                    let p1 = r1 as usize;
                    let p2 = r2 as usize;
                    let cand = extend_diff_verified(&self.hist, hist_end, p1, p2, max_k, &self.tok_succ);
                    if cand.len() > best_gap_out.len() {
                        best_gap_out = cand;
                    }
                }
            }
            if best_gap_out.len() >= 8 {
                return Some((best_gap_out, 8, true));
            }
            if best_gap_out.len() >= min_gap_out {
                short_dv = Some((best_gap_out, 8));
            }
        }

        if !self.index_lit2.is_empty() && vlen >= 12 {
            const MULTI_PAIRS: &[(usize, usize)] = &[
                (1, 2), (2, 1), (1, 3), (3, 1), (2, 2),
                (1, 4), (4, 1), (2, 3), (3, 2), (2, 4), (4, 2),
                (3, 3), (3, 4), (4, 3), (4, 4),
            ];
            for &w in &[24usize, 18usize, 14usize, 10usize, 8usize, 6usize] {
                if vlen < w + 4 {
                    continue;
                }
                let q0 = vlen - w;
                let mut anchors: [(usize, u8, &Lit2Entry); 4] = [(0, u8::MAX, &Lit2Entry { pos: [-1; 8], next_idx: 0, hits: 0 }); 4];
                let mut n_anc = 0usize;
                for off in (1..w).rev() {
                    let a = at_v(q0 + off - 1);
                    let b = at_v(q0 + off);
                    let kl2 = (((a as u32) as u64) << 32) | ((b as u32) as u64);
                    if let Some(ent) = self.index_lit2.get(&kl2) {
                        let min_h = if q0 + off < n { 2u8 } else { 1u8 };
                        if ent.hits < min_h {
                            continue;
                        }
                        if n_anc < 4 {
                            anchors[n_anc] = (off, ent.hits, ent);
                            n_anc += 1;
                        } else {
                            let mut worst = 0usize;
                            for k in 1..4 {
                                if anchors[k].1 > anchors[worst].1 {
                                    worst = k;
                                }
                            }
                            if ent.hits < anchors[worst].1 {
                                anchors[worst] = (off, ent.hits, ent);
                            }
                        }
                    }
                }
                if n_anc == 0 {
                    continue;
                }
                for i in 0..n_anc {
                    for j in i + 1..n_anc {
                        if anchors[j].1 < anchors[i].1 {
                            anchors.swap(i, j);
                        }
                    }
                }
                let mut best_baker: Vec<i32> = Vec::new();
                let mut best_baker_dv = false;
                let mut best_baker_mapped_mask: u32 = 0;
                let mut best_baker_hend: usize = 0;
                let cap = max_k.min(31);
                let mut tried_hend = [0usize; 32];
                let mut n_tried = 0usize;
                for ai in 0..n_anc {
                    let (aoff, _, aent) = anchors[ai];
                    for &p_i in &aent.pos {
                        if p_i < 1 || (p_i as usize) >= stop_p {
                            continue;
                        }
                        let pu = p_i as usize;
                        let q_anc = q0 + aoff;
                        if self.hist[pu] != at_v(q_anc) || self.hist[pu - 1] != at_v(q_anc - 1) {
                            continue;
                        }
                        let mut rules = [BakerRule::default(); 40];
                        let mut n_rm = 0usize;
                        let mut n_sem = 0usize;
                        let mut rm_hits = 0usize;
                        let mut n_lit = 2usize;
                        let mut has_variant_rule = false;
                        let mut ok = true;

                        let mut hi_r = pu + 1;
                        let mut qi_r = q_anc + 1;
                        while qi_r < vlen {
                            if hi_r >= stop_p {
                                ok = false;
                                break;
                            }
                            if self.hist[hi_r] == at_v(qi_r) {
                                n_lit += 1;
                                hi_r += 1;
                                qi_r += 1;
                                continue;
                            }
                            let mut matched_r: i32 = -1;
                            let mut conflict = false;
                            for &want_sl in &[4u8, 3u8, 2u8, 1u8] {
                                for r in 0..n_rm {
                                    let rr = rules[r];
                                    if rr.src.len != want_sl {
                                        continue;
                                    }
                                    let sl = rr.src.len as usize;
                                    let dl = rr.dst.len as usize;
                                    let mut src_m = hi_r + sl <= stop_p;
                                    if src_m {
                                        for k in 0..sl {
                                            if self.hist[hi_r + k] != rr.src.ids[k] {
                                                src_m = false;
                                                break;
                                            }
                                        }
                                    }
                                    let mut dst_m = qi_r + dl <= vlen;
                                    if dst_m {
                                        for k in 0..dl {
                                            if at_v(qi_r + k) != rr.dst.ids[k] {
                                                dst_m = false;
                                                break;
                                            }
                                        }
                                    }
                                    if src_m && dst_m {
                                        matched_r = r as i32;
                                        break;
                                    }
                                    if src_m || dst_m {
                                        conflict = true;
                                    }
                                }
                                if matched_r >= 0 {
                                    break;
                                }
                            }
                            if matched_r >= 0 {
                                let rr = rules[matched_r as usize];
                                hi_r += rr.src.len as usize;
                                qi_r += rr.dst.len as usize;
                                rm_hits += 1;
                                continue;
                            }
                            if conflict || n_sem >= 4 || n_rm >= 40 {
                                ok = false;
                                break;
                            }
                            let mut picked: Option<(usize, usize)> = None;
                            if qi_r + 1 == vlen {
                                picked = Some((1, 1));
                            } else if hi_r + 1 < stop_p && self.hist[hi_r + 1] == at_v(qi_r + 1) {
                                picked = Some((1, 1));
                            } else {
                                for &(sl, dl) in MULTI_PAIRS {
                                    if hi_r + sl + 1 < stop_p
                                        && qi_r + dl + 1 < vlen
                                        && self.hist[hi_r + sl] == at_v(qi_r + dl)
                                        && self.hist[hi_r + sl + 1] == at_v(qi_r + dl + 1)
                                    {
                                        picked = Some((sl, dl));
                                        break;
                                    }
                                }
                                if picked.is_none() {
                                    for &(sl, dl) in MULTI_PAIRS {
                                        if hi_r + sl > stop_p || qi_r + dl > vlen {
                                            continue;
                                        }
                                        let sseq = TokSeq::from_slice(&self.hist[hi_r..hi_r + sl]);
                                        let mut darr = [-1i32; 4];
                                        for k in 0..dl {
                                            darr[k] = at_v(qi_r + k);
                                        }
                                        let dseq = TokSeq { ids: darr, len: dl as u8 };
                                        let Some((sv, dv)) = self.same_variant_rows(sseq, dseq) else {
                                            continue;
                                        };
                                        let end_ok = qi_r + dl == vlen
                                            || (hi_r + sl < stop_p && self.hist[hi_r + sl] == at_v(qi_r + dl));
                                        let mut adj_ok = false;
                                        if !end_ok && hi_r + sl < stop_p && qi_r + dl < vlen {
                                            for s2 in 0..VARIANT_SLOTS {
                                                let vs2 = sv[s2];
                                                let vd2 = dv[s2];
                                                if vs2.len == 0 || vd2.len == 0 {
                                                    continue;
                                                }
                                                let sl2 = vs2.len as usize;
                                                let dl2 = vd2.len as usize;
                                                if hi_r + sl + sl2 <= stop_p && qi_r + dl + dl2 <= vlen {
                                                    let mut ok2 = true;
                                                    for k in 0..sl2 {
                                                        if self.hist[hi_r + sl + k] != vs2.ids[k] {
                                                            ok2 = false;
                                                            break;
                                                        }
                                                    }
                                                    if ok2 {
                                                        for k in 0..dl2 {
                                                            if at_v(qi_r + dl + k) != vd2.ids[k] {
                                                                ok2 = false;
                                                                break;
                                                            }
                                                        }
                                                    }
                                                    if ok2 {
                                                        adj_ok = true;
                                                        break;
                                                    }
                                                }
                                            }
                                        }
                                        if end_ok || adj_ok {
                                            picked = Some((sl, dl));
                                            break;
                                        }
                                    }
                                }
                            }
                            let Some((sl, dl)) = picked else {
                                ok = false;
                                break;
                            };
                            if hi_r + sl > stop_p || qi_r + dl > vlen {
                                ok = false;
                                break;
                            }
                            let src = TokSeq::from_slice(&self.hist[hi_r..hi_r + sl]);
                            let mut darr = [-1i32; 4];
                            for k in 0..dl {
                                darr[k] = at_v(qi_r + k);
                            }
                            let dst = TokSeq { ids: darr, len: dl as u8 };
                            rules[n_rm] = BakerRule { src, dst };
                            n_rm += 1;
                            n_sem += 1;
                            if self.expand_baker_variants(&mut rules, &mut n_rm, src, dst) {
                                has_variant_rule = true;
                            }
                            hi_r += sl;
                            qi_r += dl;
                            rm_hits += 1;
                        }
                        let h_end = hi_r;
                        if !ok || h_end >= stop_p || h_end > n.saturating_sub(2) {
                            continue;
                        }
                        if extra_len == 0 && h_end >= n.saturating_sub(2) {
                            continue;
                        }
                        if tried_hend[..n_tried].contains(&h_end) {
                            continue;
                        }

                        let mut hi_l = pu - 1;
                        let mut qi_l = q_anc - 1;
                        while qi_l > q0 {
                            if hi_l == 0 {
                                ok = false;
                                break;
                            }
                            if self.hist[hi_l - 1] == at_v(qi_l - 1) {
                                n_lit += 1;
                                hi_l -= 1;
                                qi_l -= 1;
                                continue;
                            }
                            let mut matched_r: i32 = -1;
                            let mut conflict = false;
                            for &want_sl in &[4u8, 3u8, 2u8, 1u8] {
                                for r in 0..n_rm {
                                    let rr = rules[r];
                                    if rr.src.len != want_sl {
                                        continue;
                                    }
                                    let sl = rr.src.len as usize;
                                    let dl = rr.dst.len as usize;
                                    let mut src_m = hi_l >= sl;
                                    if src_m {
                                        for k in 0..sl {
                                            if self.hist[hi_l - sl + k] != rr.src.ids[k] {
                                                src_m = false;
                                                break;
                                            }
                                        }
                                    }
                                    let mut dst_m = qi_l >= q0 + dl;
                                    if dst_m {
                                        for k in 0..dl {
                                            if at_v(qi_l - dl + k) != rr.dst.ids[k] {
                                                dst_m = false;
                                                break;
                                            }
                                        }
                                    }
                                    if src_m && dst_m {
                                        matched_r = r as i32;
                                        break;
                                    }
                                    if src_m || dst_m {
                                        conflict = true;
                                    }
                                }
                                if matched_r >= 0 {
                                    break;
                                }
                            }
                            if matched_r >= 0 {
                                let rr = rules[matched_r as usize];
                                hi_l -= rr.src.len as usize;
                                qi_l -= rr.dst.len as usize;
                                rm_hits += 1;
                                continue;
                            }
                            if conflict || n_sem >= 4 || n_rm >= 40 {
                                ok = false;
                                break;
                            }
                            let mut picked: Option<(usize, usize)> = None;
                            if qi_l == q0 + 1 {
                                picked = Some((1, 1));
                            } else if hi_l >= 2 && self.hist[hi_l - 2] == at_v(qi_l - 2) {
                                picked = Some((1, 1));
                            } else {
                                for &(sl, dl) in MULTI_PAIRS {
                                    if hi_l >= sl + 2
                                        && qi_l >= q0 + dl + 2
                                        && self.hist[hi_l - sl - 1] == at_v(qi_l - dl - 1)
                                        && self.hist[hi_l - sl - 2] == at_v(qi_l - dl - 2)
                                    {
                                        picked = Some((sl, dl));
                                        break;
                                    }
                                }
                                if picked.is_none() {
                                    for &(sl, dl) in MULTI_PAIRS {
                                        if hi_l < sl || qi_l < q0 + dl {
                                            continue;
                                        }
                                        let sseq = TokSeq::from_slice(&self.hist[hi_l - sl..hi_l]);
                                        let mut darr = [-1i32; 4];
                                        for k in 0..dl {
                                            darr[k] = at_v(qi_l - dl + k);
                                        }
                                        let dseq = TokSeq { ids: darr, len: dl as u8 };
                                        let Some((sv, dv)) = self.same_variant_rows(sseq, dseq) else {
                                            continue;
                                        };
                                        let end_ok = qi_l == q0 + dl
                                            || (hi_l >= sl + 1 && qi_l >= q0 + dl + 1 && self.hist[hi_l - sl - 1] == at_v(qi_l - dl - 1));
                                        let mut adj_ok = false;
                                        if !end_ok && hi_l > sl && qi_l > q0 + dl {
                                            for s2 in 0..VARIANT_SLOTS {
                                                let vs2 = sv[s2];
                                                let vd2 = dv[s2];
                                                if vs2.len == 0 || vd2.len == 0 {
                                                    continue;
                                                }
                                                let sl2 = vs2.len as usize;
                                                let dl2 = vd2.len as usize;
                                                if hi_l >= sl + sl2 && qi_l >= q0 + dl + dl2 {
                                                    let mut ok2 = true;
                                                    for k in 0..sl2 {
                                                        if self.hist[hi_l - sl - sl2 + k] != vs2.ids[k] {
                                                            ok2 = false;
                                                            break;
                                                        }
                                                    }
                                                    if ok2 {
                                                        for k in 0..dl2 {
                                                            if at_v(qi_l - dl - dl2 + k) != vd2.ids[k] {
                                                                ok2 = false;
                                                                break;
                                                            }
                                                        }
                                                    }
                                                    if ok2 {
                                                        adj_ok = true;
                                                        break;
                                                    }
                                                }
                                            }
                                        }
                                        if end_ok || adj_ok {
                                            picked = Some((sl, dl));
                                            break;
                                        }
                                    }
                                }
                            }
                            let Some((sl, dl)) = picked else {
                                ok = false;
                                break;
                            };
                            if hi_l < sl || qi_l < q0 + dl {
                                ok = false;
                                break;
                            }
                            let src = TokSeq::from_slice(&self.hist[hi_l - sl..hi_l]);
                            let mut darr = [-1i32; 4];
                            for k in 0..dl {
                                darr[k] = at_v(qi_l - dl + k);
                            }
                            let dst = TokSeq { ids: darr, len: dl as u8 };
                            rules[n_rm] = BakerRule { src, dst };
                            n_rm += 1;
                            n_sem += 1;
                            if self.expand_baker_variants(&mut rules, &mut n_rm, src, dst) {
                                has_variant_rule = true;
                            }
                            hi_l -= sl;
                            qi_l -= dl;
                            rm_hits += 1;
                        }
                        let n_units = n_lit + rm_hits;
                        let single_sem_ok = has_variant_rule && n_sem == 1 && rm_hits >= 2 && n_lit >= 6 && n_lit * 2 >= n_units;
                        if !ok || n_sem == 0 || (!single_sem_ok && n_lit * 3 < n_units * 2) {
                            continue;
                        }
                        if n_tried < 32 {
                            tried_hend[n_tried] = h_end;
                            n_tried += 1;
                        }
                        let lit_tail = h_end > 0 && self.hist[h_end - 1] == at_v(vtail);
                        let is_strong_ctx = lit_tail
                            && n_units >= 8
                            && n_sem <= 2
                            && rm_hits > n_sem
                            && (single_sem_ok || n_lit * 4 >= n_units * 3);
                        let allow_rare_lit = is_strong_ctx && has_variant_rule;
                        let mut cand = Vec::with_capacity(cap);
                        let mut cand_rm_hits = 0usize;
                        let mut cand_mapped_mask: u32 = 0;
                        let mut hp = h_end;
                        while cand.len() < cap && hp < hist_end {
                            let mut mapped: i32 = -1;
                            for &want_sl in &[4u8, 3u8, 2u8, 1u8] {
                                for r in 0..n_rm {
                                    let rr = rules[r];
                                    if rr.src.len != want_sl {
                                        continue;
                                    }
                                    let sl = rr.src.len as usize;
                                    if hp + sl <= hist_end {
                                        let mut all_eq = true;
                                        for k in 0..sl {
                                            if self.hist[hp + k] != rr.src.ids[k] {
                                                all_eq = false;
                                                break;
                                            }
                                        }
                                        if all_eq {
                                            mapped = r as i32;
                                            break;
                                        }
                                    }
                                }
                                if mapped >= 0 {
                                    break;
                                }
                            }
                            if mapped >= 0 {
                                let rr = rules[mapped as usize];
                                let dl = rr.dst.len as usize;
                                if cand.len() + dl > cap {
                                    break;
                                }
                                for k in 0..dl {
                                    let bit_i = cand.len();
                                    cand.push(rr.dst.ids[k]);
                                    if bit_i < 32 {
                                        cand_mapped_mask |= 1u32 << bit_i;
                                    }
                                }
                                cand_rm_hits += 1;
                                hp += rr.src.len as usize;
                            } else {
                                let ht = self.hist[hp];
                                if allow_rare_lit || self.tok_freq.get(&ht).copied().unwrap_or(0) >= 2 {
                                    cand.push(ht);
                                    hp += 1;
                                } else {
                                    break;
                                }
                            }
                        }
                        let is_cand_dv = is_strong_ctx
                            && cand.len() >= 6
                            && cand_rm_hits >= 1;
                        if (is_cand_dv && !best_baker_dv) || (is_cand_dv == best_baker_dv && cand.len() > best_baker.len()) {
                            best_baker_dv = is_cand_dv;
                            best_baker = cand;
                            best_baker_mapped_mask = cand_mapped_mask;
                            best_baker_hend = h_end;
                        }
                    }
                    if best_baker_dv && best_baker.len() >= cap {
                        break;
                    }
                }
                let min_baker = if extra_len > 0 { 2usize } else { 3usize };
                if best_baker.len() >= min_baker {
                    if let Some((ref sout, _)) = short_dv {
                        let slen = sout.len();
                        let div_at_end = slen < 32
                            && ((best_baker_mapped_mask >> slen) & 1) != 0
                            && best_baker.starts_with(sout);
                        let div_merged_last = slen >= 1
                            && slen <= 32
                            && ((best_baker_mapped_mask >> (slen - 1)) & 1) != 0
                            && best_baker.starts_with(&sout[..slen - 1]);
                        if best_baker_dv && (div_at_end || div_merged_last) && best_baker.len() > slen + 2 {
                            if extra_len <= 1 && best_baker_hend > 0 {
                                self.last_match_end.set(best_baker_hend + best_baker.len());
                            }
                            return Some((best_baker, 8, true));
                        }
                    } else if best_baker_dv && (!exact_div_zero || (best_baker_mapped_mask & 1) != 0) {
                        if extra_len <= 1 && best_baker_hend > 0 {
                            self.last_match_end.set(best_baker_hend + best_baker.len());
                        }
                        return Some((best_baker, 7, true));
                    } else if !exact_div_zero && weak_single.is_none() {
                        if extra_len <= 1 && best_baker_hend > 0 {
                            self.last_match_end.set(best_baker_hend + best_baker.len());
                        }
                        return Some((best_baker, 7, false));
                    }
                }
            }
        }
        if let Some((sout, smlen)) = short_dv {
            if extra_len <= 1 && best_pos >= 0 {
                self.last_match_end.set(best_pos as usize + sout.len());
            }
            return Some((sout, smlen, true));
        }
        if let Some((wout, wmlen)) = weak_single {
            if extra_len <= 1 && best_pos >= 0 {
                self.last_match_end.set(best_pos as usize + wout.len());
            }
            return Some((wout, wmlen, false));
        }
        let cursor = self.last_match_end.get();
        if !exact_div_zero && cursor > 0 && cursor + 2 < stop_p && vtail >= 1 {
            let p_lo = cursor.saturating_sub(2).max(1);
            let p_hi = (cursor + 18).min(stop_p);
            let t_prev = at_v(vtail - 1);
            let t_cur = at_v(vtail);
            for p in p_lo..p_hi {
                if self.hist[p] == t_cur && self.hist[p - 1] == t_prev {
                    let lim = max_k.min(8).min(hist_end.saturating_sub(p + 1));
                    let mut cand = Vec::with_capacity(lim);
                    for d in 0..lim {
                        let ht = self.hist[p + 1 + d];
                        if self.tok_freq.get(&ht).copied().unwrap_or(0) >= 2 {
                            cand.push(ht);
                        } else {
                            break;
                        }
                    }
                    if cand.len() >= 2 {
                        if extra_len <= 1 {
                            self.last_match_end.set(p + cand.len());
                        }
                        return Some((cand, 4, false));
                    }
                }
            }
        }
        None
    }

    pub fn probe_anchor(&self, anchor: i32, max_k: usize) -> Option<(Vec<i32>, bool)> {
        self.probe_anchor_streak(anchor, max_k, false)
    }

    pub fn probe_anchor_streak(&self, anchor: i32, max_k: usize, in_streak: bool) -> Option<(Vec<i32>, bool)> {
        if max_k < 2 {
            return None;
        }
        let (tail, _mlen, is_dv) = self.probe_extra_streak(&[anchor], max_k - 1, 4, in_streak)?;
        if tail.is_empty() {
            return None;
        }
        let mut out = Vec::with_capacity(tail.len() + 1);
        out.push(anchor);
        out.extend_from_slice(&tail);
        Some((out, is_dv))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ngram_draft_matches_repeated_suffix() {
        let mut h: Vec<i32> = (1..40).collect();
        h.extend_from_slice(&[2, 3, 4, 5, 6, 7, 8, 9]);
        let d = ngram_draft_cfg(&h, 10, 32, false).expect("should match");
        assert_eq!(d.len(), 24);
        assert_eq!(&d[..5], &[10, 11, 12, 13, 14]);
    }

    #[test]
    fn skeleton_sam_json_variable_gap_diff_verified() {
        let mut sam = SkeletonSam::new();
        let mut h = Vec::new();
        h.extend_from_slice(&[100, 101, 102, 103, 50, 51, 52, 53, 54, 55, 56]);
        h.extend_from_slice(&[100, 101, 102, 200, 50, 51, 52, 53, 54, 55, 56]);
        h.extend_from_slice(&[100, 101, 102, 300, 301]);
        sam.feed(&h);
        let (draft, is_dv) = sam.probe_anchor(50, 31).expect("gap skeleton should match");
        assert!(is_dv);
        assert_eq!(&draft, &[50, 51, 52, 53, 54, 55, 56, 100, 101, 102]);
        let (draft2, is_dv2) = sam_probe_with_dv(&h, 50, 31, false).expect("stateless gap should match");
        assert!(is_dv2);
        assert_eq!(&draft2, &[50, 51, 52, 53, 54, 55, 56, 100, 101, 102]);
    }

    #[test]
    fn skeleton_sam_forward_cursor_realigns_after_small_mismatch() {
        let mut sam = SkeletonSam::new();
        let mut h = Vec::new();
        h.extend_from_slice(&[10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]);
        h.extend_from_slice(&[10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]);
        h.extend_from_slice(&[10, 11, 12]);
        sam.feed(&h);
        let (d1, dv1) = sam.probe_anchor(13, 6).expect("initial match");
        assert!(dv1);
        assert_eq!(d1, vec![13, 14, 15, 16, 17, 18]);
        let (d2, _ml2, dv2) = sam.probe_extra_streak(&[999, 20, 21], 6, 4, false).expect("realign after 1-tok edit");
        assert!(!dv2);
        assert_eq!(&d2[..4], &[22, 23, 24, 25]);
    }

    #[test]
    fn skeleton_sam_baker_renaming_bijection() {
        let mut sam = SkeletonSam::new();
        let mut h = Vec::new();
        h.extend_from_slice(&[10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 90, 40, 50, 60]);
        h.extend_from_slice(&[10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 91, 40, 50, 60]);
        h.extend_from_slice(&[10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 99]);
        sam.feed(&h);
        let (draft, _mlen, _dv) = sam.probe_extra(&[], 8, 4).expect("baker should rename");
        assert_eq!(&draft[..3], &[40, 50, 60]);
    }

    #[test]
    fn skeleton_sam_exact_multi_diff_stopping() {
        let mut sam = SkeletonSam::new();
        let mut h = Vec::new();
        h.extend_from_slice(&[1, 2, 3, 4, 10, 11, 12, 99]);
        h.extend_from_slice(&[1, 2, 3, 4, 10, 11, 12, 88]);
        h.extend_from_slice(&[1, 2, 3]);
        sam.feed(&h);
        let (draft, is_dv) = sam.probe_anchor(4, 16).expect("diff stopping should match");
        assert!(is_dv);
        assert_eq!(&draft, &[4, 10, 11, 12]);
    }

    #[test]
    fn skeleton_sam_counter_extrapolation() {
        let mut succ = vec![-1i32; 256];
        succ[201] = 202;
        succ[202] = 203;
        succ[211] = 212;
        succ[212] = 213;
        let mut sam = SkeletonSam::with_tok_succ(std::sync::Arc::new(succ));
        let mut h = Vec::new();
        h.extend_from_slice(&[1, 2, 3, 4, 201, 10, 11, 211, 12, 13, 14]);
        h.extend_from_slice(&[1, 2, 3, 4, 202, 10, 11, 212, 12, 13, 14]);
        h.extend_from_slice(&[1, 2, 3]);
        sam.feed(&h);
        let (draft, is_dv) = sam.probe_anchor(4, 16).expect("counter extrapolation should match");
        assert!(is_dv);
        assert_eq!(&draft, &[4, 203, 10, 11, 213, 12, 13, 14, 1, 2, 3]);
    }

    #[test]
    fn skeleton_sam_streak_single_hit_promotion() {
        let mut sam = SkeletonSam::new();
        let mut h: Vec<i32> = (10..60).collect();
        h.extend_from_slice(&[10, 11, 12, 13, 14, 15, 16, 17, 18, 19]);
        sam.feed(&h);
        let (d0, dv0) = sam.probe_anchor_streak(20, 20, false).expect("single hit should match");
        assert!(!dv0);
        assert_eq!(&d0[..5], &[20, 21, 22, 23, 24]);
        let (d1, dv1) = sam.probe_anchor_streak(20, 20, true).expect("streak single hit should promote");
        assert!(dv1);
        assert_eq!(d1.len(), 17);
        assert_eq!(&d1[..5], &[20, 21, 22, 23, 24]);
    }

    #[test]
    fn skeleton_sam_baker_confirmed_clone_dv() {
        let mut sam = SkeletonSam::new();
        let mut h = Vec::new();
        let tpl = |id: i32| vec![
            10, 11, id, 12, 13, 14, 15, id, 16, 17, 18, 19, 20, 21,
            22, 23, id, 24, 25, 26, 27, 28,
        ];
        h.extend_from_slice(&tpl(901));
        h.extend_from_slice(&tpl(902));
        h.extend_from_slice(&[10, 11, 903, 12, 13, 14, 15, 903, 16, 17, 18, 19, 20]);
        sam.feed(&h);
        let (draft, is_dv) = sam.probe_anchor_streak(21, 16, false).expect("confirmed baker clone should match");
        assert!(is_dv);
        assert_eq!(&draft[..8], &[21, 22, 23, 903, 24, 25, 26, 27]);
    }

    #[test]
    fn skeleton_sam_baker_case_paired_variants() {
        let mut variants = vec![[TokSeq::EMPTY; VARIANT_SLOTS]; 1024];
        let set_row = |v: &mut Vec<VariantRow>, ids: [i32; 8]| {
            let mut row = [TokSeq::EMPTY; VARIANT_SLOTS];
            for s in 0..8 {
                if ids[s] >= 0 {
                    row[s] = TokSeq::one(ids[s]);
                }
            }
            for &id in &ids {
                if id >= 0 {
                    v[id as usize] = row;
                }
            }
        };
        set_row(&mut variants, [900, 901, 902, 903, 904, 905, 906, 907]);
        set_row(&mut variants, [910, 911, 912, 913, 914, 915, 916, 917]);
        set_row(&mut variants, [920, 921, 922, 923, 924, 925, 926, 927]);
        let mut sam = SkeletonSam::with_tables(
            std::sync::Arc::new(Vec::new()),
            std::sync::Arc::new(variants),
            std::sync::Arc::new(std::collections::HashMap::new()),
        );
        let mut h = Vec::new();
        let block = |lo: i32, ti: i32, slo: i32, sti: i32, pl: i32| vec![
            10, 11, ti, 12, 13, 14, ti, 15, 16, 17, 18, sti, 19, 20,
            21, 22, 23, slo, 24, 25, pl, 26, 27, lo, 28, 29, 30,
        ];
        h.extend_from_slice(&block(900, 901, 902, 903, 904));
        h.extend_from_slice(&block(910, 911, 912, 913, 914));
        h.extend_from_slice(&[10, 11, 921, 12, 13, 14, 921, 15, 16, 17, 18, 923, 19]);
        sam.feed(&h);
        let (draft, is_dv) = sam.probe_anchor_streak(20, 20, false).expect("case-paired baker should match");
        assert!(is_dv);
        assert_eq!(&draft[..12], &[20, 21, 22, 23, 922, 24, 25, 924, 26, 27, 920, 28]);
    }

    #[test]
    fn skeleton_sam_baker_rarest_anchor_across_noise() {
        let mut variants = vec![[TokSeq::EMPTY; VARIANT_SLOTS]; 1024];
        let set_row = |v: &mut Vec<VariantRow>, ids: [i32; 8]| {
            let mut row = [TokSeq::EMPTY; VARIANT_SLOTS];
            for s in 0..8 {
                if ids[s] >= 0 {
                    row[s] = TokSeq::one(ids[s]);
                }
            }
            for &id in &ids {
                if id >= 0 {
                    v[id as usize] = row;
                }
            }
        };
        set_row(&mut variants, [900, 901, 902, 903, 904, 905, 906, 907]);
        set_row(&mut variants, [910, 911, 912, 913, 914, 915, 916, 917]);
        let mut sam = SkeletonSam::with_tables(
            std::sync::Arc::new(Vec::new()),
            std::sync::Arc::new(variants),
            std::sync::Arc::new(std::collections::HashMap::new()),
        );
        let mut h = Vec::new();
        h.extend_from_slice(&[300, 301, 901, 302, 303, 904, 304, 305, 50, 51, 306, 307, 900, 308, 309, 310, 311]);
        for k in 0..12 {
            h.extend_from_slice(&[400 + k, 410 + k, 50, 51, 420 + k, 430 + k, 306, 307, 308, 309, 310, 311]);
        }
        h.extend_from_slice(&[300, 301, 911, 302, 303, 914, 304, 305, 50]);
        sam.feed(&h);
        let (draft, is_dv) = sam.probe_anchor_streak(51, 16, false).expect("rarest anchor should survive common tail noise");
        assert!(is_dv);
        assert_eq!(&draft[..8], &[51, 306, 307, 910, 308, 309, 310, 311]);
    }

    #[test]
    fn skeleton_sam_baker_multi_token_identifier_renaming() {
        let mut variants = vec![[TokSeq::EMPTY; VARIANT_SLOTS]; 1024];
        let mut seq_variants = std::collections::HashMap::new();
        let make_row = |sl: &[TokSeq]| -> VariantRow {
            let mut r = [TokSeq::EMPTY; VARIANT_SLOTS];
            for (i, &s) in sl.iter().enumerate() {
                r[i] = s;
            }
            r
        };
        let author_row = make_row(&[
            TokSeq::one(900), TokSeq::one(901), TokSeq::one(902), TokSeq::one(903),
            TokSeq::one(904), TokSeq::one(905), TokSeq::one(906), TokSeq::one(907),
            TokSeq::from_slice(&[95, 900]), TokSeq::from_slice(&[95, 904]),
            TokSeq::from_slice(&[700, 701]), TokSeq::from_slice(&[91, 900]),
        ]);
        let pub_row = make_row(&[
            TokSeq::from_slice(&[950, 951, 952]), TokSeq::one(961), TokSeq::one(962), TokSeq::one(963),
            TokSeq::from_slice(&[950, 951, 953]), TokSeq::from_slice(&[954, 951, 953]), TokSeq::one(966), TokSeq::one(967),
            TokSeq::from_slice(&[95, 950, 951, 952]), TokSeq::from_slice(&[95, 950, 951, 953]),
            TokSeq::from_slice(&[710, 711]), TokSeq::from_slice(&[720, 711]),
        ]);
        let book_row = make_row(&[
            TokSeq::one(800), TokSeq::one(801), TokSeq::one(802), TokSeq::one(803),
            TokSeq::one(804), TokSeq::one(805), TokSeq::one(806), TokSeq::one(807),
            TokSeq::one(808), TokSeq::from_slice(&[95, 804]),
            TokSeq::from_slice(&[40, 800]), TokSeq::from_slice(&[91, 800]),
        ]);
        for row in [author_row, pub_row, book_row] {
            for &seq in &row {
                if seq.len == 1 {
                    variants[seq.ids[0] as usize] = row;
                } else if seq.len >= 2 {
                    seq_variants.insert(seq, row);
                }
            }
        }
        let mut sam = SkeletonSam::with_tables(
            std::sync::Arc::new(Vec::new()),
            std::sync::Arc::new(variants),
            std::sync::Arc::new(seq_variants),
        );
        let mut h = Vec::new();
        h.extend_from_slice(&[
            10, 11, 801, 12, 13, 14, 808, 15, 16, 17, 95, 804, 18, 19,
            20, 21, 800, 22, 23, 804, 24, 25, 801, 26, 27, 28,
        ]);
        h.extend_from_slice(&[
            10, 11, 901, 12, 13, 14, 95, 900, 15, 16, 17, 95, 904, 18, 19,
            20, 21, 900, 22, 23, 904, 24, 25, 901, 26, 27, 28,
        ]);
        h.extend_from_slice(&[
            10, 11, 961, 12, 13, 14, 95, 950, 951, 952, 15, 16, 17, 95, 950, 951, 953, 18,
        ]);
        sam.feed(&h);
        let (draft1, is_dv1) = sam.probe_anchor_streak(19, 24, false).expect("1-to-3/2-to-4 baker should rename");
        assert!(is_dv1);
        assert_eq!(&draft1[..15], &[19, 20, 21, 950, 951, 952, 22, 23, 950, 951, 953, 24, 25, 961, 26]);
        let mut h2 = Vec::new();
        h2.extend_from_slice(&[
            10, 11, 901, 12, 13, 14, 95, 900, 15, 16, 17, 95, 904, 18, 19,
            20, 21, 95, 900, 22, 23, 904, 24, 25, 901, 26, 27, 28,
        ]);
        h2.extend_from_slice(&[
            10, 11, 961, 12, 13, 14, 95, 950, 951, 952, 15, 16, 17, 95, 950, 951, 953, 18, 19,
            20, 21, 95, 950, 951, 952, 22, 23, 950, 951, 953, 24, 25, 961, 26, 27, 28,
        ]);
        h2.extend_from_slice(&[
            10, 11, 801, 12, 13, 14, 808, 15, 16, 17, 95, 804, 18,
        ]);
        sam.reset();
        sam.feed(&h2);
        let (draft2, is_dv2) = sam.probe_anchor_streak(19, 20, false).expect("4-to-1/3-to-1 baker should rename");
        assert!(is_dv2);
        assert_eq!(&draft2[..11], &[19, 20, 21, 808, 22, 23, 804, 24, 25, 801, 26]);
        let mut h3 = Vec::new();
        h3.extend_from_slice(&[
            30, 31, 904, 32, 700, 701, 33, 34, 904, 91, 900, 35, 36, 902, 37,
            38, 39, 904, 32, 700, 701, 33, 41, 42, 902, 43,
        ]);
        h3.extend_from_slice(&[
            30, 31, 950, 951, 953, 32, 710, 711, 33, 34, 950, 951, 953, 720, 711, 35, 36, 962,
        ]);
        sam.reset();
        sam.feed(&h3);
        let (draft3, is_dv3) = sam.probe_anchor_streak(37, 20, false).expect("punct-merged and adjacent baker should rename");
        assert!(is_dv3);
        assert_eq!(&draft3[..13], &[37, 38, 39, 950, 951, 953, 32, 710, 711, 33, 41, 42, 962]);
    }

    #[test]
    fn skeleton_sam_json_diff_stop_not_overridden_by_unmapped_baker() {
        let mut sam = SkeletonSam::new();
        let mut h = Vec::new();
        let node = |id: i32, mem: i32| vec![
            10, 11, id, 12, 13, 14, id, 15, 16, 17, 18, 19, 20, 21, 22, mem, 23, 24, id, 25, 26,
        ];
        h.extend_from_slice(&node(901, 512));
        h.extend_from_slice(&node(902, 256));
        h.extend_from_slice(&node(903, 512));
        h.extend_from_slice(&[10, 11, 904, 12, 13, 14, 904, 15, 16, 17, 18, 19]);
        sam.feed(&h);
        let (draft, is_dv) = sam.probe_anchor_streak(20, 20, false).expect("diff stop should match");
        assert!(is_dv);
        assert_eq!(&draft, &[20, 21, 22]);
    }
}
