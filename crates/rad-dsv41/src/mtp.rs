use anyhow::Result;
use rad_cuda::comm::Tp2Comm;
use rad_cuda::{CudaBuf, CudaFail, CudaPinnedBuf};
use crate::config::DeepseekV41Config;
use crate::engine::{MAX_BATCH, SW_TOTAL_RING};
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
        Ok(Self {
            main_norm,
            main_proj,
            final_norm,
            markov_embed,
            markov_head,
            markov_head_i8,
            markov_head_scale,
            conf_head,
            conf_mk_bias,
            d_conf_base: CudaPinnedBuf::new(64 * 4).map_err(CudaFail)?,
            layers,
            kv_caches,
            d_taps_f16: CudaBuf::new(MAX_BATCH * 3 * d * 2).map_err(CudaFail)?,
            d_main_proj: CudaBuf::new(MAX_BATCH * d * 2).map_err(CudaFail)?,
            d_main_x: CudaBuf::new(MAX_BATCH * d * 2).map_err(CudaFail)?,
            d_logits_row: CudaBuf::new(vocab_local * 2).map_err(CudaFail)?,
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

pub fn ngram_draft_cfg(history: &[i32], anchor: i32, max_k: usize, in_edit: bool) -> Option<Vec<i32>> {
    let n = history.len();
    if n < 12 || max_k < 8 {
        return None;
    }
    let c = history[n - 1];
    let b = history[n - 2];
    let mut best_pos: Option<usize> = None;
    let mut best_len = 0usize;
    let min_i = n.saturating_sub(65536).max(4);
    let mut i = n.saturating_sub(9);
    while i >= min_i {
        if history[i] == anchor && history[i - 1] == c && history[i - 2] == b {
            let mut mlen = 3usize;
            let lim = 64usize.min(i).min(n);
            while mlen < lim && history[i - mlen] == history[n - mlen] {
                mlen += 1;
            }
            if mlen >= 5 && mlen > best_len {
                best_len = mlen;
                best_pos = Some(i);
                if mlen >= 16 {
                    break;
                }
            }
        }
        i -= 1;
    }
    let pos = best_pos?;
    let cap_k = if in_edit {
        if best_len >= 20 {
            max_k
        } else if best_len >= 10 {
            max_k.min(32)
        } else {
            max_k.min(16)
        }
    } else if best_len >= 9 {
        max_k.min(16)
    } else {
        max_k.min(8)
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
    } else if avail >= 16 {
        16
    } else if avail >= 12 {
        12
    } else if avail >= 8 {
        8
    } else {
        return None;
    };
    let mut out = Vec::with_capacity(take);
    out.push(anchor);
    out.extend_from_slice(&history[(pos + 1)..(pos + take)]);
    Some(out)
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
