use anyhow::Result;
use rad_core::{StandardLlm, Tokenizer};
use std::path::Path;

pub struct Flux3TextEncoder {
    llm: StandardLlm,
    tokenizer: Tokenizer,
    pad_token_id: i32,
    pad_multiple: usize,
    out_layers: Vec<usize>,
    cache: Vec<(String, Vec<f32>, usize)>,
}

impl Flux3TextEncoder {
    pub fn load(
        model_path: &Path,
        tokenizer_path: &Path,
        pad_multiple: usize,
        out_layers: Vec<usize>,
        prefer_q4: bool,
    ) -> Result<Self> {
        let max_layer = out_layers.iter().copied().max().unwrap_or(32);
        let llm = StandardLlm::load_encoder(model_path, 512, max_layer, prefer_q4)?;
        let tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|e| anyhow::anyhow!("flux3 tokenizer {}: {e}", tokenizer_path.display()))?;
        let pad_token_id = tokenizer
            .token_to_id("<|endoftext|>")
            .map(|x| x as i32)
            .unwrap_or(llm.cfg.pad_token_id);
        Ok(Self {
            llm,
            tokenizer,
            pad_token_id,
            pad_multiple,
            out_layers,
            cache: Vec::new(),
        })
    }

    pub fn encode(&mut self, prompt: &str) -> Result<(Vec<f32>, usize)> {
        if let Some(pos) = self.cache.iter().position(|(k, _, _)| k == prompt) {
            let entry = self.cache.remove(pos);
            let out = (entry.1.clone(), entry.2);
            self.cache.push(entry);
            return Ok(out);
        }
        let formatted = format!(
            "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        );
        let enc = self
            .tokenizer
            .encode(formatted, false)
            .map_err(|e| anyhow::anyhow!("encode failed: {e}"))?;
        let mut ids: Vec<i32> = enc.get_ids().iter().map(|&x| x as i32).collect();
        let max_len = 512usize;
        if ids.len() > max_len {
            ids.truncate(max_len);
        }
        let real_len = ids.len();
        let padded_len = (((real_len + self.pad_multiple - 1) / self.pad_multiple) * self.pad_multiple)
            .max(self.pad_multiple)
            .min(max_len);
        ids.resize(padded_len, self.pad_token_id);
        let mut attn_mask = vec![0i32; padded_len];
        let mut pos_ids = vec![1i32; padded_len];
        for i in 0..real_len {
            attn_mask[i] = 1;
            pos_ids[i] = i as i32;
        }
        let embeds = self
            .llm
            .encode_hidden_layers(&ids, &pos_ids, &attn_mask, &self.out_layers)?;
        if self.cache.len() >= 16 {
            self.cache.remove(0);
        }
        self.cache.push((prompt.to_string(), embeds.clone(), padded_len));
        Ok((embeds, padded_len))
    }
}
