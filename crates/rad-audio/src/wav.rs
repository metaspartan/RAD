use crate::config::AudioFormat;
use anyhow::{anyhow, Result};
use std::collections::HashMap;
use std::path::Path;

pub fn encode_audio(samples: &[f32], sample_rate: u32, channels: u16, format: AudioFormat) -> Vec<u8> {
    match format {
        AudioFormat::Wav => encode_wav_pcm16(samples, sample_rate, channels),
        AudioFormat::Pcm16 => encode_raw_pcm16(samples),
        AudioFormat::PcmF32 => {
            let mut out = Vec::with_capacity(samples.len() * 4);
            for &s in samples {
                out.extend_from_slice(&s.clamp(-1.0, 1.0).to_le_bytes());
            }
            out
        }
    }
}

pub fn encode_raw_pcm16(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let v = (clamped * 32767.0).round() as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn encode_wav_pcm16(samples: &[f32], sample_rate: u32, channels: u16) -> Vec<u8> {
    let ch = channels.max(1);
    let data_bytes = (samples.len() * 2) as u32;
    let byte_rate = sample_rate * (ch as u32) * 2;
    let block_align = ch * 2;
    let riff_size = 36u32.saturating_add(data_bytes);
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&ch.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn decode_wav_f32(bytes: &[u8]) -> Result<(Vec<f32>, u32, u16)> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(anyhow!("invalid wav header"));
    }
    let mut off = 12usize;
    let mut audio_fmt = 1u16;
    let mut channels = 1u16;
    let mut sample_rate = 24000u32;
    let mut bits_per_sample = 16u16;
    while off + 8 <= bytes.len() {
        let id = &bytes[off..off + 4];
        let sz = u32::from_le_bytes([bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]]) as usize;
        let body = &bytes[off + 8..(off + 8 + sz).min(bytes.len())];
        if id == b"fmt " && body.len() >= 16 {
            audio_fmt = u16::from_le_bytes([body[0], body[1]]);
            channels = u16::from_le_bytes([body[2], body[3]]);
            sample_rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
            bits_per_sample = u16::from_le_bytes([body[14], body[15]]);
        } else if id == b"data" {
            let mut out = Vec::new();
            if audio_fmt == 3 && bits_per_sample == 32 {
                out.reserve(body.len() / 4);
                for ch in body.chunks_exact(4) {
                    out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                }
            } else if audio_fmt == 1 && bits_per_sample == 16 {
                out.reserve(body.len() / 2);
                for ch in body.chunks_exact(2) {
                    let v = i16::from_le_bytes([ch[0], ch[1]]);
                    out.push(v as f32 / 32768.0);
                }
            } else if audio_fmt == 1 && bits_per_sample == 24 {
                out.reserve(body.len() / 3);
                for ch in body.chunks_exact(3) {
                    let mut v = (ch[0] as i32) | ((ch[1] as i32) << 8) | ((ch[2] as i32) << 16);
                    if (v & 0x800000) != 0 {
                        v |= !0xFFFFFF;
                    }
                    out.push(v as f32 / 8388608.0);
                }
            } else {
                return Err(anyhow!("unsupported wav format={audio_fmt} bits={bits_per_sample}"));
            }
            return Ok((out, sample_rate, channels));
        }
        off += 8 + sz + (sz & 1);
    }
    Err(anyhow!("wav missing data chunk"))
}

pub fn resample_linear(samples: &[f32], channels: u16, src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if src_sr == dst_sr || samples.is_empty() || src_sr == 0 || dst_sr == 0 {
        return samples.to_vec();
    }
    let ch = channels.max(1) as usize;
    let src_frames = samples.len() / ch;
    let dst_frames = ((src_frames as f64) * (dst_sr as f64) / (src_sr as f64)).round().max(1.0) as usize;
    let mut out = vec![0.0f32; dst_frames * ch];
    let ratio = (src_frames as f64) / (dst_frames as f64);
    for i in 0..dst_frames {
        let pos = (i as f64) * ratio;
        let idx = (pos.floor() as usize).min(src_frames.saturating_sub(1));
        let next = (idx + 1).min(src_frames.saturating_sub(1));
        let frac = (pos - idx as f64) as f32;
        for c in 0..ch {
            let a = samples[idx * ch + c];
            let b = samples[next * ch + c];
            out[i * ch + c] = a + (b - a) * frac;
        }
    }
    out
}

pub fn stitch_chunks_hann(chunks: &[Vec<f32>], overlap_samples: usize, channels: usize) -> Vec<f32> {
    if chunks.is_empty() {
        return Vec::new();
    }
    if chunks.len() == 1 || overlap_samples == 0 {
        let mut out = Vec::new();
        for c in chunks {
            out.extend_from_slice(c);
        }
        return out;
    }
    let ov_elems = overlap_samples * channels.max(1);
    let mut out = chunks[0].clone();
    for chunk in &chunks[1..] {
        let eff_ov = ov_elems.min(out.len()).min(chunk.len());
        let eff_frames = eff_ov / channels.max(1);
        let base = out.len() - eff_ov;
        for f in 0..eff_frames {
            let t = (f as f32 + 0.5) / (eff_frames.max(1) as f32);
            let w_new = 0.5 - 0.5 * (std::f32::consts::PI * t).cos();
            let w_old = 1.0 - w_new;
            for c in 0..channels.max(1) {
                let idx = f * channels.max(1) + c;
                out[base + idx] = out[base + idx] * w_old + chunk[idx] * w_new;
            }
        }
        out.extend_from_slice(&chunk[eff_ov..]);
    }
    out
}

pub struct PthArchive {
    data: Vec<u8>,
    entries: HashMap<String, (usize, usize)>,
}

impl PthArchive {
    pub fn open(path: &Path) -> Result<Self> {
        let data = std::fs::read(path)?;
        let entries = parse_zip_stored_entries(&data)?;
        Ok(Self { data, entries })
    }

    pub fn entry_names(&self) -> Vec<&str> {
        self.entries.keys().map(|s| s.as_str()).collect()
    }

    pub fn get_bytes(&self, name: &str) -> Option<&[u8]> {
        let &(off, len) = self.entries.get(name)?;
        self.data.get(off..off + len)
    }

    pub fn storage_count(&self) -> usize {
        self.entries.keys().filter(|k| k.contains("/data/")).count()
    }

    pub fn get_storage_f32(&self, storage_key: &str) -> Option<Vec<f32>> {
        let suffix = format!("/data/{storage_key}");
        let name = self.entries.keys().find(|k| k.ends_with(&suffix) || k.as_str() == storage_key)?;
        let raw = self.get_bytes(name)?;
        if raw.len() % 4 != 0 {
            return None;
        }
        let mut out = Vec::with_capacity(raw.len() / 4);
        for ch in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
        }
        Some(out)
    }
}

fn parse_zip_stored_entries(data: &[u8]) -> Result<HashMap<String, (usize, usize)>> {
    let mut eocd = None;
    let min_pos = data.len().saturating_sub(65557);
    if data.len() >= 22 {
        let mut i = data.len() - 22;
        loop {
            if data[i..i + 4] == [0x50, 0x4b, 0x05, 0x06] {
                eocd = Some(i);
                break;
            }
            if i == min_pos {
                break;
            }
            i -= 1;
        }
    }
    let eocd_off = eocd.ok_or_else(|| anyhow!("not a zip/pth archive"))?;
    let cd_entries = u16::from_le_bytes([data[eocd_off + 10], data[eocd_off + 11]]) as usize;
    let cd_off = u32::from_le_bytes([
        data[eocd_off + 16], data[eocd_off + 17], data[eocd_off + 18], data[eocd_off + 19],
    ]) as usize;
    let mut out = HashMap::with_capacity(cd_entries);
    let mut p = cd_off;
    for _ in 0..cd_entries {
        if p + 46 > data.len() || data[p..p + 4] != [0x50, 0x4b, 0x01, 0x02] {
            break;
        }
        let comp_method = u16::from_le_bytes([data[p + 10], data[p + 11]]);
        let comp_sz = u32::from_le_bytes([data[p + 20], data[p + 21], data[p + 22], data[p + 23]]) as usize;
        let name_len = u16::from_le_bytes([data[p + 28], data[p + 29]]) as usize;
        let extra_len = u16::from_le_bytes([data[p + 30], data[p + 31]]) as usize;
        let comment_len = u16::from_le_bytes([data[p + 32], data[p + 33]]) as usize;
        let lfh_off = u32::from_le_bytes([data[p + 42], data[p + 43], data[p + 44], data[p + 45]]) as usize;
        let name = String::from_utf8_lossy(&data[p + 46..(p + 46 + name_len).min(data.len())]).to_string();
        if comp_method == 0 && lfh_off + 30 <= data.len() && data[lfh_off..lfh_off + 4] == [0x50, 0x4b, 0x03, 0x04] {
            let l_name = u16::from_le_bytes([data[lfh_off + 26], data[lfh_off + 27]]) as usize;
            let l_extra = u16::from_le_bytes([data[lfh_off + 28], data[lfh_off + 29]]) as usize;
            let body_off = lfh_off + 30 + l_name + l_extra;
            if body_off + comp_sz <= data.len() {
                out.insert(name, (body_off, comp_sz));
            }
        }
        p += 46 + name_len + extra_len + comment_len;
    }
    Ok(out)
}
