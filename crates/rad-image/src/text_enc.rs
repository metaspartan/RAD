use crate::config::PromptTemplate;
use anyhow::Result;
use rad_core::{StandardLlm, Tokenizer};
use rad_gguf::{GgufFile, Value};
use std::path::Path;
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::bpe::{Vocab, BPE};
use tokenizers::pre_tokenizers::byte_level::ByteLevel;

const FLUX2_MISTRAL_SYSTEM_PROMPT: &str = "You are an AI that reasons about image descriptions. You give structured responses focusing on object relationships, object attribution and actions without speculation.";

pub fn load_tokenizer_from_gguf(gguf_path: &Path) -> Result<Tokenizer> {
    let g = GgufFile::open(gguf_path)
        .map_err(|e| anyhow::anyhow!("open gguf tokenizer {}: {e}", gguf_path.display()))?;
    let tokens: Vec<String> = match g.kv.get("tokenizer.ggml.tokens") {
        Some(Value::Arr(arr)) => arr
            .iter()
            .map(|v| match v {
                Value::Str(s) => s.clone(),
                _ => String::new(),
            })
            .collect(),
        _ => anyhow::bail!("missing tokenizer.ggml.tokens in {}", gguf_path.display()),
    };
    let mut vocab = Vocab::with_capacity(tokens.len());
    for (idx, tok) in tokens.iter().enumerate() {
        vocab.insert(tok.clone(), idx as u32);
    }
    let merges: Vec<(String, String)> = match g.kv.get("tokenizer.ggml.merges") {
        Some(Value::Arr(arr)) => arr
            .iter()
            .filter_map(|v| match v {
                Value::Str(s) => s.split_once(' ').map(|(a, b)| (a.to_string(), b.to_string())),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    };
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .build()
        .map_err(|e| anyhow::anyhow!("bpe build failed: {e}"))?;
    let mut tok = Tokenizer::new(bpe);
    tok.with_pre_tokenizer(Some(ByteLevel::new(false, true, false)));
    tok.with_decoder(Some(ByteLevelDecoder::new(false, true, false)));
    if let Some(Value::Arr(types)) = g.kv.get("tokenizer.ggml.token_type") {
        let mut special = Vec::new();
        for (idx, v) in types.iter().enumerate() {
            let ty = match v {
                Value::I32(x) => *x,
                Value::U32(x) => *x as i32,
                _ => 1,
            };
            if ty == 3 || ty == 4 {
                if let Some(t) = tokens.get(idx) {
                    if !t.is_empty() {
                        special.push(tokenizers::AddedToken::from(t.clone(), true));
                    }
                }
            }
        }
        if !special.is_empty() {
            tok.add_special_tokens(&special);
        }
    }
    Ok(tok)
}

pub struct Flux3TextEncoder {
    llm: StandardLlm,
    tokenizer: Tokenizer,
    prompt_template: PromptTemplate,
    bos_token_id: Option<i32>,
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
        prompt_template: PromptTemplate,
        prefer_q4: bool,
    ) -> Result<Self> {
        let max_layer = out_layers.iter().copied().max().unwrap_or(32);
        let llm = StandardLlm::load_encoder(model_path, 512, max_layer, prefer_q4)?;
        let tokenizer = if tokenizer_path.is_file()
            && tokenizer_path.extension().and_then(|s| s.to_str()) != Some("gguf")
        {
            Tokenizer::from_file(tokenizer_path)
                .map_err(|e| anyhow::anyhow!("flux tokenizer {}: {e}", tokenizer_path.display()))?
        } else {
            let src_gguf = if tokenizer_path.is_file() { tokenizer_path } else { model_path };
            load_tokenizer_from_gguf(src_gguf)?
        };
        let pad_token_id = match prompt_template {
            PromptTemplate::Mistral => tokenizer
                .token_to_id("<pad>")
                .or_else(|| tokenizer.token_to_id("</s>"))
                .map(|x| x as i32)
                .unwrap_or(11),
            PromptTemplate::Qwen3 => tokenizer
                .token_to_id("<|endoftext|>")
                .map(|x| x as i32)
                .unwrap_or(llm.cfg.pad_token_id),
        };
        let bos_token_id = match prompt_template {
            PromptTemplate::Mistral => tokenizer
                .token_to_id("<s>")
                .map(|x| x as i32)
                .or(Some(1)),
            PromptTemplate::Qwen3 => None,
        };
        Ok(Self {
            llm,
            tokenizer,
            prompt_template,
            bos_token_id,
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
        let formatted = match self.prompt_template {
            PromptTemplate::Qwen3 => format!(
                "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
            ),
            PromptTemplate::Mistral => format!(
                "[SYSTEM_PROMPT]{FLUX2_MISTRAL_SYSTEM_PROMPT}[/SYSTEM_PROMPT][INST]{prompt}[/INST]"
            ),
        };
        let enc = self
            .tokenizer
            .encode(formatted, false)
            .map_err(|e| anyhow::anyhow!("encode failed: {e}"))?;
        let mut ids: Vec<i32> = Vec::with_capacity(enc.get_ids().len() + 1);
        if let Some(bos) = self.bos_token_id {
            if enc.get_ids().first().copied() != Some(bos as u32) {
                ids.push(bos);
            }
        }
        ids.extend(enc.get_ids().iter().map(|&x| x as i32));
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
