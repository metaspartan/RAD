use crate::config::PromptTemplate;
use anyhow::Result;
use rad_core::{StandardLlm, Tokenizer};
use rad_gguf::{GgufFile, Value};
use std::path::Path;
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::bpe::{Vocab, BPE};
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::SplitDelimiterBehavior;

const QWEN_PRE_REGEX: &str = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
const LLAMA3_PRE_REGEX: &str = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
const DEEPSEEK_PRE_REGEX: &str = "[\\r\\n]|\\s?[A-Za-zµÀ-ÖØ-öø-ÿ]+|\\s?\\p{N}{1,3}|[\\s\\p{P}\\p{S}]|[^\\s\\p{P}\\p{S}A-Za-zµÀ-ÖØ-öø-ÿ\\p{N}]+";

const FLUX2_MISTRAL_SYSTEM_PROMPT: &str = "You are an AI that reasons about image descriptions. You give structured responses focusing on object relationships, object attribution and actions without speculation.";
const QWEN21_SYS_PROMPT: &str = "Comprehend and analyze the provided prompt.";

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
    let pre_name = match g.kv.get("tokenizer.ggml.pre") {
        Some(Value::Str(s)) => s.as_str(),
        _ => "",
    };
    let pre_regex = match pre_name {
        "qwen2" | "qwen3" | "qwen4" | "qwen35" | "qwen3_5" => Some(QWEN_PRE_REGEX),
        "llama-bpe" | "llama3" | "falcon3" | "dbrx" | "smaug-bpe" | "command-r" => Some(LLAMA3_PRE_REGEX),
        "deepseek-llm" | "deepseek-coder" | "deepseek-v3" | "deepseek-r1-qwen" => Some(DEEPSEEK_PRE_REGEX),
        _ => None,
    };
    let mut bpe_builder = BPE::builder().vocab_and_merges(vocab, merges);
    if pre_regex.is_some() {
        bpe_builder = bpe_builder.ignore_merges(true);
    }
    let bpe = bpe_builder
        .build()
        .map_err(|e| anyhow::anyhow!("bpe build failed: {e}"))?;
    let mut tok = Tokenizer::new(bpe);
    if let Some(pat) = pre_regex {
        let split = Split::new(
            SplitPattern::Regex(pat.to_string()),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(|e| anyhow::anyhow!("gguf pre-tokenizer regex failed: {e}"))?;
        tok.with_pre_tokenizer(Some(PreTokenizerWrapper::Sequence(Sequence::new(vec![
            PreTokenizerWrapper::Split(split),
            PreTokenizerWrapper::ByteLevel(ByteLevel::new(false, false, false)),
        ]))));
        tok.with_decoder(Some(ByteLevelDecoder::new(false, false, false)));
    } else {
        tok.with_pre_tokenizer(Some(ByteLevel::new(false, true, true)));
        tok.with_decoder(Some(ByteLevelDecoder::new(false, true, true)));
    }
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

fn decode_b64(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in s.bytes() {
        let v = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            _ => continue,
        };
        buf = (buf << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    out
}

fn byte_level_table() -> [char; 256] {
    let mut used = [false; 256];
    let mut tbl = ['\0'; 256];
    for b in 33u16..=126 {
        used[b as usize] = true;
        tbl[b as usize] = char::from_u32(b as u32).unwrap();
    }
    for b in 161u16..=172 {
        used[b as usize] = true;
        tbl[b as usize] = char::from_u32(b as u32).unwrap();
    }
    for b in 174u16..=255 {
        used[b as usize] = true;
        tbl[b as usize] = char::from_u32(b as u32).unwrap();
    }
    let mut n = 0u32;
    for b in 0..256 {
        if !used[b] {
            tbl[b] = char::from_u32(256 + n).unwrap();
            n += 1;
        }
    }
    tbl
}

pub fn load_tokenizer_from_tiktoken(tiktoken_path: &Path) -> Result<Tokenizer> {
    let raw = std::fs::read_to_string(tiktoken_path)
        .map_err(|e| anyhow::anyhow!("read tiktoken {}: {e}", tiktoken_path.display()))?;
    let tbl = byte_level_table();
    let mut entries: Vec<(Vec<u8>, u32)> = Vec::new();
    let mut bytes_to_rank: std::collections::HashMap<Vec<u8>, u32> = std::collections::HashMap::new();
    for line in raw.lines() {
        let mut it = line.split_whitespace();
        let Some(b64) = it.next() else { continue };
        let Some(rk_s) = it.next() else { continue };
        let Ok(rk) = rk_s.parse::<u32>() else { continue };
        let bytes = decode_b64(b64);
        bytes_to_rank.insert(bytes.clone(), rk);
        entries.push((bytes, rk));
    }
    entries.sort_by_key(|(_, rk)| *rk);
    let to_bl = |bs: &[u8]| -> String {
        let mut s = String::with_capacity(bs.len() * 2);
        for &b in bs {
            s.push(tbl[b as usize]);
        }
        s
    };
    let mut vocab = Vocab::with_capacity(entries.len() + 64);
    let mut merges: Vec<(String, String)> = Vec::with_capacity(entries.len());
    for (bytes, rk) in &entries {
        vocab.insert(to_bl(bytes), *rk);
        if bytes.len() > 1 {
            let mut best_split: Option<(usize, u32)> = None;
            for sp in 1..bytes.len() {
                if let (Some(&r1), Some(&r2)) = (bytes_to_rank.get(&bytes[..sp]), bytes_to_rank.get(&bytes[sp..])) {
                    let score = r1.max(r2);
                    if score < *rk && best_split.map(|(_, bs)| score < bs).unwrap_or(true) {
                        best_split = Some((sp, score));
                    }
                }
            }
            if let Some((sp, _)) = best_split {
                merges.push((to_bl(&bytes[..sp]), to_bl(&bytes[sp..])));
            }
        }
    }
    let mut special: Vec<tokenizers::AddedToken> = Vec::new();
    if let Some(dir) = tiktoken_path.parent() {
        let cfg_p = dir.join("tokenizer_config.json");
        if cfg_p.is_file() {
            if let Ok(txt) = std::fs::read_to_string(&cfg_p) {
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(&txt) {
                    if let Some(dec) = val.get("added_tokens_decoder").and_then(|v| v.as_object()) {
                        let mut added: Vec<(u32, String, bool)> = Vec::new();
                        for (id_s, obj) in dec {
                            if let (Ok(id), Some(content)) = (id_s.parse::<u32>(), obj.get("content").and_then(|v| v.as_str())) {
                                let is_sp = obj.get("special").and_then(|v| v.as_bool()).unwrap_or(true);
                                added.push((id, content.to_string(), is_sp));
                            }
                        }
                        added.sort_by_key(|(id, _, _)| *id);
                        for (id, content, is_sp) in added {
                            vocab.entry(content.clone()).or_insert(id);
                            special.push(tokenizers::AddedToken::from(content, is_sp));
                        }
                    }
                }
            }
        }
    }
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .build()
        .map_err(|e| anyhow::anyhow!("tiktoken bpe build failed: {e}"))?;
    let mut tok = Tokenizer::new(bpe);
    tok.with_pre_tokenizer(Some(ByteLevel::new(false, true, true)));
    tok.with_decoder(Some(ByteLevelDecoder::new(false, true, true)));
    if !special.is_empty() {
        tok.add_special_tokens(&special);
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
    unpadded: bool,
    drop_idx: usize,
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
        unpadded: bool,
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
            PromptTemplate::Qwen3 | PromptTemplate::QwenImage21 | PromptTemplate::Krea2 => tokenizer
                .token_to_id("<|endoftext|>")
                .map(|x| x as i32)
                .unwrap_or(llm.cfg.pad_token_id),
        };
        let bos_token_id = match prompt_template {
            PromptTemplate::Mistral => tokenizer
                .token_to_id("<s>")
                .map(|x| x as i32)
                .or(Some(1)),
            PromptTemplate::Qwen3 | PromptTemplate::QwenImage21 | PromptTemplate::Krea2 => None,
        };
        let drop_idx = if prompt_template == PromptTemplate::QwenImage21 {
            let sys_str = format!("<|im_start|>system\n{QWEN21_SYS_PROMPT}<|im_end|>\n");
            tokenizer
                .encode(sys_str, false)
                .map(|e| e.get_ids().len())
                .unwrap_or(0)
        } else {
            0
        };
        Ok(Self {
            llm,
            tokenizer,
            prompt_template,
            bos_token_id,
            pad_token_id,
            pad_multiple,
            unpadded,
            drop_idx,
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
            PromptTemplate::Qwen3 | PromptTemplate::Krea2 => format!(
                "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
            ),
            PromptTemplate::Mistral => format!(
                "[SYSTEM_PROMPT]{FLUX2_MISTRAL_SYSTEM_PROMPT}[/SYSTEM_PROMPT][INST]{prompt}[/INST]"
            ),
            PromptTemplate::QwenImage21 => {
                let p = if prompt.is_empty() { " " } else { prompt };
                format!(
                    "<|im_start|>system\n{QWEN21_SYS_PROMPT}<|im_end|>\n<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n"
                )
            }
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
        let (run_len, attn_mask, pos_ids) = if self.unpadded {
            let mask = vec![1i32; real_len];
            let pos: Vec<i32> = (0..real_len).map(|i| i as i32).collect();
            (real_len, mask, pos)
        } else {
            let padded_len = (((real_len + self.pad_multiple - 1) / self.pad_multiple) * self.pad_multiple)
                .max(self.pad_multiple)
                .min(max_len);
            ids.resize(padded_len, self.pad_token_id);
            let mut mask = vec![0i32; padded_len];
            let mut pos = vec![1i32; padded_len];
            for i in 0..real_len {
                mask[i] = 1;
                pos[i] = i as i32;
            }
            (padded_len, mask, pos)
        };
        let mut embeds = self
            .llm
            .encode_hidden_layers(&ids, &pos_ids, &attn_mask, &self.out_layers)?;
        let out_len = if self.drop_idx > 0 && run_len > self.drop_idx {
            let stride = embeds.len() / run_len;
            embeds = embeds[self.drop_idx * stride..].to_vec();
            run_len - self.drop_idx
        } else {
            run_len
        };
        if self.cache.len() >= 16 {
            self.cache.remove(0);
        }
        self.cache.push((prompt.to_string(), embeds.clone(), out_len));
        Ok((embeds, out_len))
    }
}

pub fn load_tokenizer_any(tokenizer_path: &Path, fallback_model: &Path) -> Result<Tokenizer> {
    if tokenizer_path.is_file()
        && tokenizer_path.extension().and_then(|s| s.to_str()) != Some("gguf")
    {
        Tokenizer::from_file(tokenizer_path)
            .map_err(|e| anyhow::anyhow!("tokenizer {}: {e}", tokenizer_path.display()))
    } else {
        let src_gguf = if tokenizer_path.is_file() { tokenizer_path } else { fallback_model };
        load_tokenizer_from_gguf(src_gguf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_u32(buf: &mut Vec<u8>, v: u32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn write_u64(buf: &mut Vec<u8>, v: u64) {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn write_str(buf: &mut Vec<u8>, s: &str) {
        write_u64(buf, s.len() as u64);
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn gguf_qwen4_pre_tokenizer_splits_digits_and_code() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        write_u32(&mut buf, 3);
        write_u64(&mut buf, 0);
        write_u64(&mut buf, 4);

        write_str(&mut buf, "tokenizer.ggml.pre");
        write_u32(&mut buf, 8);
        write_str(&mut buf, "qwen4");

        let vocab = [
            "4", "0", "9", "6", "40", "96", "4096", "x", "\u{0120}=", "\u{0120}", "=", "<|im_start|>",
        ];
        write_str(&mut buf, "tokenizer.ggml.tokens");
        write_u32(&mut buf, 9);
        write_u32(&mut buf, 8);
        write_u64(&mut buf, vocab.len() as u64);
        for t in vocab {
            write_str(&mut buf, t);
        }

        let merges = ["4 0", "9 6", "40 96", "\u{0120} ="];
        write_str(&mut buf, "tokenizer.ggml.merges");
        write_u32(&mut buf, 9);
        write_u32(&mut buf, 8);
        write_u64(&mut buf, merges.len() as u64);
        for m in merges {
            write_str(&mut buf, m);
        }

        let types = [1i32, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3];
        write_str(&mut buf, "tokenizer.ggml.token_type");
        write_u32(&mut buf, 9);
        write_u32(&mut buf, 5);
        write_u64(&mut buf, types.len() as u64);
        for ty in types {
            buf.extend_from_slice(&ty.to_le_bytes());
        }

        let path = std::env::temp_dir().join("rad_test_qwen4_pre.gguf");
        std::fs::write(&path, &buf).unwrap();
        let tok = load_tokenizer_from_gguf(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        let enc = tok.encode("x = 4096", false).unwrap();
        assert_eq!(enc.get_tokens(), &["x", "\u{0120}=", "\u{0120}", "4", "0", "9", "6"]);
        assert_eq!(tok.decode(enc.get_ids(), false).unwrap(), "x = 4096");
        let sp = tok.encode("<|im_start|>4096", false).unwrap();
        assert_eq!(sp.get_ids(), &[11, 0, 1, 2, 3]);
    }

    #[test]
    fn gguf_pre_tokenizer_supports_llama3_and_deepseek() {
        for pre in ["llama3", "deepseek-v3", "qwen2"] {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"GGUF");
            write_u32(&mut buf, 3);
            write_u64(&mut buf, 0);
            write_u64(&mut buf, 4);

            write_str(&mut buf, "tokenizer.ggml.pre");
            write_u32(&mut buf, 8);
            write_str(&mut buf, pre);

            let vocab = ["hello", "\u{0120}world", "\u{0120}", "world", "123", "1", "2", "3"];
            write_str(&mut buf, "tokenizer.ggml.tokens");
            write_u32(&mut buf, 9);
            write_u32(&mut buf, 8);
            write_u64(&mut buf, vocab.len() as u64);
            for t in vocab {
                write_str(&mut buf, t);
            }

            let merges = ["\u{0120} world"];
            write_str(&mut buf, "tokenizer.ggml.merges");
            write_u32(&mut buf, 9);
            write_u32(&mut buf, 8);
            write_u64(&mut buf, merges.len() as u64);
            for m in merges {
                write_str(&mut buf, m);
            }

            let types = [1i32; 8];
            write_str(&mut buf, "tokenizer.ggml.token_type");
            write_u32(&mut buf, 9);
            write_u32(&mut buf, 5);
            write_u64(&mut buf, types.len() as u64);
            for ty in types {
                buf.extend_from_slice(&ty.to_le_bytes());
            }

            let path = std::env::temp_dir().join(format!("rad_test_{pre}_pre.gguf"));
            std::fs::write(&path, &buf).unwrap();
            let tok = load_tokenizer_from_gguf(&path).unwrap();
            let _ = std::fs::remove_file(&path);

            let enc = tok.encode("hello world", false).unwrap();
            assert_eq!(tok.decode(enc.get_ids(), false).unwrap(), "hello world");
        }
    }
}
