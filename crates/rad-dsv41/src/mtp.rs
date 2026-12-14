use anyhow::Result;
use rad_cuda::comm::Tp2Comm;
use rad_cuda::{CudaBuf, CudaFail};
use crate::config::DeepseekV41Config;
use crate::engine::{MAX_BATCH, SW_TOTAL_RING};
use crate::safetensors::SafetensorsIndex;
use crate::weights::{load_f16_and_i8_row_shard, load_raw_buf_replicated, Exl3Linear, LayerWeights};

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
        let markov_embed = load_raw_buf_replicated(idx.as_deref_mut(), &format!("mtp.{}.markov_head.embed.weight", n_mtp - 1), comm)?;
        let m_rank = tc.dspark_markov_rank.max(1);
        let (markov_head, markov_head_i8, markov_head_scale) = load_f16_and_i8_row_shard(
            idx.as_deref_mut(),
            &format!("mtp.{}.markov_head.head.weight", n_mtp - 1),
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
        let d = tc.hidden_size;
        let vocab_local = tc.vocab_size / comm.world_size();
        Ok(Self {
            main_norm,
            main_proj,
            final_norm,
            markov_embed,
            markov_head,
            markov_head_i8,
            markov_head_scale,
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

pub fn ngram_draft_cfg(history: &[i32], anchor: i32, max_k: usize, in_edit: bool) -> Option<Vec<i32>> {
    let n = history.len();
    if n < 12 || max_k < 8 {
        return None;
    }
    let c = history[n - 1];
    let b = history[n - 2];
    let mut best_pos: Option<usize> = None;
    let mut best_len = 0usize;
    let mut i = n.saturating_sub(9);
    while i >= 4 {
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
