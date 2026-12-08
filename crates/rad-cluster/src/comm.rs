use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::time::{Duration, Instant};
use crate::discovery::NodeCapability;
use crate::planner::ParallelMode;
use crate::rdma::{RdmaChannel, RdmaEndpointInfo};

pub const OP_HELLO: u8 = 1;
pub const OP_PING: u8 = 2;
pub const OP_ALLREDUCE_F32: u8 = 3;
pub const OP_ALLREDUCE_F16: u8 = 4;
pub const OP_ALLREDUCE_Q8: u8 = 5;
pub const OP_SHARD_MATVEC: u8 = 6;
pub const OP_RDMA_HANDSHAKE: u8 = 7;
pub const OP_RDMA_BENCH: u8 = 8;
pub const OP_LOAD_SHARD: u8 = 10;
pub const OP_RESET_STATE: u8 = 11;
pub const OP_TP_FORWARD: u8 = 12;
pub const OP_PP_FORWARD: u8 = 13;
pub const OP_SHUTDOWN: u8 = 14;
pub const OP_TP_CMD: u8 = 15;
pub const OP_ERROR: u8 = 255;

const FRAME_MAGIC: [u8; 4] = *b"RADP";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReduceCodec {
    F32,
    F16,
    Q8Block32,
}

impl ReduceCodec {
    pub fn op_code(self) -> u8 {
        match self {
            Self::F32 => OP_ALLREDUCE_F32,
            Self::F16 => OP_ALLREDUCE_F16,
            Self::Q8Block32 => OP_ALLREDUCE_Q8,
        }
    }

    pub fn from_op(op: u8) -> Option<Self> {
        match op {
            OP_ALLREDUCE_F32 => Some(Self::F32),
            OP_ALLREDUCE_F16 => Some(Self::F16),
            OP_ALLREDUCE_Q8 => Some(Self::Q8Block32),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "fp32",
            Self::F16 => "fp16",
            Self::Q8Block32 => "q8-delta",
        }
    }

    pub fn from_name(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "f32" | "fp32" => Self::F32,
            "f16" | "fp16" => Self::F16,
            _ => Self::Q8Block32,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardLoadReq {
    pub model_path: String,
    pub model_basename: String,
    pub max_ctx: usize,
    pub prefer_q4: bool,
    pub mode: ParallelMode,
    pub rank: usize,
    pub world_size: usize,
    pub layer_start: usize,
    pub layer_end: usize,
    pub q_head_start: usize,
    pub q_head_count: usize,
    pub kv_head_start: usize,
    pub kv_head_count: usize,
    pub ff_col_start: usize,
    pub ff_col_count: usize,
    pub conv_start: usize,
    pub conv_count: usize,
    pub codec: ReduceCodec,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardLoadResp {
    pub ok: bool,
    pub error: Option<String>,
    pub resolved_path: String,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub vocab_size: usize,
    pub load_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TpForwardReq {
    pub pos0: usize,
    pub tokens: Vec<i32>,
    pub codec: ReduceCodec,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PpForwardResp {
    pub is_final: bool,
    pub next_token: i32,
    pub compute_ms: f64,
}

pub trait ClusterRpcHandler: Send + Sync + 'static {
    fn on_load_shard(&self, req: &ShardLoadReq) -> Result<ShardLoadResp>;
    fn on_reset(&self) -> Result<()>;
    fn on_tp_forward(&self, req: &TpForwardReq, link: &mut WorkerLink) -> Result<f64>;
    fn on_tp_cmd(&self, _payload: &[u8], _link: &mut WorkerLink) -> Result<()> {
        Err(anyhow!("tp_cmd not implemented"))
    }
    fn on_pp_forward(
        &self,
        pos0: usize,
        n_tok: usize,
        hidden_in: &[f32],
        codec: ReduceCodec,
        hidden_out: &mut Vec<f32>,
    ) -> Result<PpForwardResp>;
}

pub struct NoopHandler;
impl ClusterRpcHandler for NoopHandler {
    fn on_load_shard(&self, _req: &ShardLoadReq) -> Result<ShardLoadResp> {
        Err(anyhow!("worker started without GPU inference handler"))
    }
    fn on_reset(&self) -> Result<()> {
        Ok(())
    }
    fn on_tp_forward(&self, _req: &TpForwardReq, _link: &mut WorkerLink) -> Result<f64> {
        Err(anyhow!("worker started without GPU inference handler"))
    }
    fn on_pp_forward(
        &self,
        _pos0: usize,
        _n_tok: usize,
        _hidden_in: &[f32],
        _codec: ReduceCodec,
        _hidden_out: &mut Vec<f32>,
    ) -> Result<PpForwardResp> {
        Err(anyhow!("worker started without GPU inference handler"))
    }
}

pub fn tune_socket(stream: &TcpStream) {
    let _ = stream.set_nodelay(true);
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        let fd = stream.as_raw_fd();
        let buf_sz: libc::c_int = 4 * 1024 * 1024;
        unsafe {
            libc::setsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_SNDBUF,
                &buf_sz as *const _ as *const libc::c_void,
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            );
            libc::setsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_RCVBUF,
                &buf_sz as *const _ as *const libc::c_void,
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            );
            #[cfg(target_os = "linux")]
            {
                let busy_us: libc::c_int = 50;
                libc::setsockopt(
                    fd,
                    libc::SOL_SOCKET,
                    46,
                    &busy_us as *const _ as *const libc::c_void,
                    std::mem::size_of::<libc::c_int>() as libc::socklen_t,
                );
            }
        }
    }
    set_quickack(stream);
}

#[inline]
pub fn set_quickack(stream: &TcpStream) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        let fd = stream.as_raw_fd();
        let one: libc::c_int = 1;
        unsafe {
            libc::setsockopt(
                fd,
                libc::IPPROTO_TCP,
                libc::TCP_QUICKACK,
                &one as *const _ as *const libc::c_void,
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            );
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = stream;
}

#[inline]
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = (bits & 0x007F_FFFF) >> 13;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7C00
    } else {
        sign | ((exp as u16) << 10) | (mant as u16)
    }
}

#[inline]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as i32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let v = (mant as f32) * 5.960_464_5e-8_f32;
            if sign != 0 { -v } else { v }
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        let e = ((exp - 15 + 127) as u32) << 23;
        f32::from_bits(sign | e | (mant << 13))
    }
}

pub fn codec_wire_len(codec: ReduceCodec, n: usize) -> usize {
    match codec {
        ReduceCodec::F32 => 4 + n * 4,
        ReduceCodec::F16 => 4 + n * 2,
        ReduceCodec::Q8Block32 => 4 + ((n + 31) / 32) * 36,
    }
}

pub fn encode_q8_block32_into(src: &[f32], out: &mut Vec<u8>) {
    let n = src.len();
    let total = codec_wire_len(ReduceCodec::Q8Block32, n);
    out.resize(total, 0);
    let _ = encode_q8_block32_slice(src, out);
}

pub fn encode_q8_block32_slice(src: &[f32], out: &mut [u8]) -> Option<usize> {
    let n = src.len();
    let nblk = (n + 31) / 32;
    let total = 4 + nblk * 36;
    if out.len() < total {
        return None;
    }
    out[0..4].copy_from_slice(&(n as u32).to_le_bytes());
    let mut pos = 4usize;
    for b in 0..nblk {
        let off = b * 32;
        let end = (off + 32).min(n);
        let mut amax = 0.0f32;
        for &v in &src[off..end] {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let scale = if amax > 1e-30 { amax / 127.0 } else { 0.0 };
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        out[pos..pos + 4].copy_from_slice(&scale.to_le_bytes());
        pos += 4;
        for i in 0..(end - off) {
            out[pos + i] = ((src[off + i] * inv).round().clamp(-127.0, 127.0) as i8) as u8;
        }
        for i in (end - off)..32 {
            out[pos + i] = 0;
        }
        pos += 32;
    }
    Some(total)
}

pub fn encode_q8_block32(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    encode_q8_block32_into(src, &mut out);
    out
}

pub fn decode_q8_block32_into(buf: &[u8], dst: &mut Vec<f32>) -> Result<()> {
    if buf.len() < 4 {
        return Err(anyhow!("short q8 payload"));
    }
    let n = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    let nblk = (n + 31) / 32;
    if buf.len() < 4 + nblk * 36 {
        return Err(anyhow!("truncated q8 payload"));
    }
    dst.resize(n, 0.0);
    let mut pos = 4usize;
    for b in 0..nblk {
        let scale = f32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
        pos += 4;
        let off = b * 32;
        let end = (off + 32).min(n);
        for i in 0..(end - off) {
            dst[off + i] = (buf[pos + i] as i8 as f32) * scale;
        }
        pos += 32;
    }
    Ok(())
}

pub fn decode_q8_block32_add(buf: &[u8], dst: &mut [f32]) -> Result<()> {
    if buf.len() < 4 {
        return Err(anyhow!("short q8 payload"));
    }
    let n = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    let nblk = (n + 31) / 32;
    if buf.len() < 4 + nblk * 36 || dst.len() < n {
        return Err(anyhow!("truncated q8 add payload"));
    }
    let mut pos = 4usize;
    for b in 0..nblk {
        let scale = f32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
        pos += 4;
        let off = b * 32;
        let end = (off + 32).min(n);
        for i in 0..(end - off) {
            dst[off + i] += (buf[pos + i] as i8 as f32) * scale;
        }
        pos += 32;
    }
    Ok(())
}

pub fn decode_q8_block32(buf: &[u8]) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    decode_q8_block32_into(buf, &mut out)?;
    Ok(out)
}

pub fn encode_f16_vec_into(src: &[f32], out: &mut Vec<u8>) {
    let total = 4 + src.len() * 2;
    out.resize(total, 0);
    let _ = encode_f16_vec_slice(src, out);
}

pub fn encode_f16_vec_slice(src: &[f32], out: &mut [u8]) -> Option<usize> {
    let total = 4 + src.len() * 2;
    if out.len() < total {
        return None;
    }
    out[0..4].copy_from_slice(&(src.len() as u32).to_le_bytes());
    for (i, &v) in src.iter().enumerate() {
        let p = 4 + i * 2;
        let b = f32_to_f16_bits(v).to_le_bytes();
        out[p] = b[0];
        out[p + 1] = b[1];
    }
    Some(total)
}

pub fn encode_f16_vec(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    encode_f16_vec_into(src, &mut out);
    out
}

pub fn decode_f16_vec_into(buf: &[u8], dst: &mut Vec<f32>) -> Result<()> {
    if buf.len() < 4 {
        return Err(anyhow!("short f16 payload"));
    }
    let n = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    if buf.len() < 4 + n * 2 {
        return Err(anyhow!("truncated f16 payload"));
    }
    dst.resize(n, 0.0);
    for i in 0..n {
        let p = 4 + i * 2;
        dst[i] = f16_bits_to_f32(u16::from_le_bytes([buf[p], buf[p + 1]]));
    }
    Ok(())
}

pub fn decode_f16_vec_add(buf: &[u8], dst: &mut [f32]) -> Result<()> {
    if buf.len() < 4 {
        return Err(anyhow!("short f16 payload"));
    }
    let n = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    if buf.len() < 4 + n * 2 || dst.len() < n {
        return Err(anyhow!("truncated f16 add payload"));
    }
    for i in 0..n {
        let p = 4 + i * 2;
        dst[i] += f16_bits_to_f32(u16::from_le_bytes([buf[p], buf[p + 1]]));
    }
    Ok(())
}

pub fn decode_f16_vec(buf: &[u8]) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    decode_f16_vec_into(buf, &mut out)?;
    Ok(out)
}

pub fn encode_f32_vec_into(src: &[f32], out: &mut Vec<u8>) {
    let total = 4 + src.len() * 4;
    out.resize(total, 0);
    let _ = encode_f32_vec_slice(src, out);
}

pub fn encode_bf16_vec_slice(src: &[f32], out: &mut [u8]) -> Option<usize> {
    let n = src.len();
    let total = 4 + n * 2;
    if out.len() < total {
        return None;
    }
    out[0..4].copy_from_slice(&(n as u32).to_le_bytes());
    let dst_u16 = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().add(4) as *mut u16, n) };
    let n_thr = if n >= 131072 { 8 } else { 1 };
    if n_thr == 1 {
        for (d, &v) in dst_u16.iter_mut().zip(src.iter()) {
            let bits = v.to_bits();
            let r = bits.wrapping_add(0x7fffu32.wrapping_add((bits >> 16) & 1));
            *d = (r >> 16) as u16;
        }
    } else {
        let chunk = (n + n_thr - 1) / n_thr;
        std::thread::scope(|sc| {
            for (sc_s, dc_s) in src.chunks(chunk).zip(dst_u16.chunks_mut(chunk)) {
                sc.spawn(move || {
                    for (d, &v) in dc_s.iter_mut().zip(sc_s.iter()) {
                        let bits = v.to_bits();
                        let r = bits.wrapping_add(0x7fffu32.wrapping_add((bits >> 16) & 1));
                        *d = (r >> 16) as u16;
                    }
                });
            }
        });
    }
    Some(total)
}

pub fn decode_bf16_vec_add(buf: &[u8], dst: &mut [f32]) -> Result<()> {
    if buf.len() < 4 {
        return Err(anyhow!("short bf16 payload"));
    }
    let n = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    if buf.len() < 4 + n * 2 || dst.len() < n {
        return Err(anyhow!("truncated bf16 add payload"));
    }
    let src_u16 = unsafe { std::slice::from_raw_parts(buf.as_ptr().add(4) as *const u16, n) };
    let n_thr = if n >= 131072 { 8 } else { 1 };
    if n_thr == 1 {
        for (d, &b) in dst[..n].iter_mut().zip(src_u16.iter()) {
            *d += f32::from_bits((b as u32) << 16);
        }
    } else {
        let chunk = (n + n_thr - 1) / n_thr;
        std::thread::scope(|sc| {
            for (dc_s, sc_s) in dst[..n].chunks_mut(chunk).zip(src_u16.chunks(chunk)) {
                sc.spawn(move || {
                    for (d, &b) in dc_s.iter_mut().zip(sc_s.iter()) {
                        *d += f32::from_bits((b as u32) << 16);
                    }
                });
            }
        });
    }
    Ok(())
}

fn use_auto_bf16_rdma(codec: ReduceCodec, n: usize) -> bool {
    static ALLOW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let en = *ALLOW.get_or_init(|| std::env::var("RAD_TP_F32_PREFILL").ok().as_deref() != Some("1"));
    en && codec == ReduceCodec::F32 && n >= 65536
}

pub fn encode_f32_vec_slice(src: &[f32], out: &mut [u8]) -> Option<usize> {
    let total = 4 + src.len() * 4;
    if out.len() < total {
        return None;
    }
    out[0..4].copy_from_slice(&(src.len() as u32).to_le_bytes());
    let raw = unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u8, src.len() * 4) };
    out[4..total].copy_from_slice(raw);
    Some(total)
}

pub fn encode_f32_vec(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    encode_f32_vec_into(src, &mut out);
    out
}

pub fn decode_f32_vec_into(buf: &[u8], dst: &mut Vec<f32>) -> Result<()> {
    if buf.len() < 4 {
        return Err(anyhow!("short f32 payload"));
    }
    let n = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    if buf.len() < 4 + n * 4 {
        return Err(anyhow!("truncated f32 payload"));
    }
    dst.resize(n, 0.0);
    let raw = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, n * 4) };
    raw.copy_from_slice(&buf[4..4 + n * 4]);
    Ok(())
}

pub fn decode_f32_vec_add(buf: &[u8], dst: &mut [f32]) -> Result<()> {
    if buf.len() < 4 {
        return Err(anyhow!("short f32 payload"));
    }
    let n = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    if buf.len() < 4 + n * 4 || dst.len() < n {
        return Err(anyhow!("truncated f32 add payload"));
    }
    let src_bytes = &buf[4..4 + n * 4];
    if (src_bytes.as_ptr() as usize) % 4 == 0 {
        let src = unsafe { std::slice::from_raw_parts(src_bytes.as_ptr() as *const f32, n) };
        for (d, &s) in dst[..n].iter_mut().zip(src.iter()) {
            *d += s;
        }
    } else {
        for (d, ch) in dst[..n].iter_mut().zip(src_bytes.chunks_exact(4)) {
            *d += f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
        }
    }
    Ok(())
}

pub fn decode_f32_vec(buf: &[u8]) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    decode_f32_vec_into(buf, &mut out)?;
    Ok(out)
}

pub fn encode_codec_into(codec: ReduceCodec, src: &[f32], out: &mut Vec<u8>) {
    match codec {
        ReduceCodec::F32 => encode_f32_vec_into(src, out),
        ReduceCodec::F16 => encode_f16_vec_into(src, out),
        ReduceCodec::Q8Block32 => encode_q8_block32_into(src, out),
    }
}

pub fn encode_codec_to_slice(codec: ReduceCodec, src: &[f32], out: &mut [u8]) -> Option<usize> {
    match codec {
        ReduceCodec::F32 => encode_f32_vec_slice(src, out),
        ReduceCodec::F16 => encode_f16_vec_slice(src, out),
        ReduceCodec::Q8Block32 => encode_q8_block32_slice(src, out),
    }
}

pub fn decode_codec_into(codec: ReduceCodec, buf: &[u8], dst: &mut Vec<f32>) -> Result<()> {
    match codec {
        ReduceCodec::F32 => decode_f32_vec_into(buf, dst),
        ReduceCodec::F16 => decode_f16_vec_into(buf, dst),
        ReduceCodec::Q8Block32 => decode_q8_block32_into(buf, dst),
    }
}

pub fn decode_codec_add(codec: ReduceCodec, buf: &[u8], dst: &mut [f32]) -> Result<()> {
    match codec {
        ReduceCodec::F32 => decode_f32_vec_add(buf, dst),
        ReduceCodec::F16 => decode_f16_vec_add(buf, dst),
        ReduceCodec::Q8Block32 => decode_q8_block32_add(buf, dst),
    }
}

pub fn write_frame_buf(stream: &mut TcpStream, op: u8, tag: u32, payload: &[u8], tx_buf: &mut Vec<u8>) -> Result<()> {
    tx_buf.clear();
    tx_buf.reserve(13 + payload.len());
    tx_buf.extend_from_slice(&FRAME_MAGIC);
    tx_buf.push(op);
    tx_buf.extend_from_slice(&tag.to_le_bytes());
    tx_buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    tx_buf.extend_from_slice(payload);
    stream.write_all(tx_buf)?;
    Ok(())
}

pub fn write_frame(stream: &mut TcpStream, op: u8, tag: u32, payload: &[u8]) -> Result<()> {
    let mut tx_buf = Vec::with_capacity(13 + payload.len());
    write_frame_buf(stream, op, tag, payload, &mut tx_buf)
}

pub fn read_frame_into(stream: &mut TcpStream, payload: &mut Vec<u8>) -> Result<(u8, u32)> {
    let mut hdr = [0u8; 13];
    stream.read_exact(&mut hdr)?;
    if hdr[0..4] != FRAME_MAGIC {
        return Err(anyhow!("invalid cluster frame magic"));
    }
    let op = hdr[4];
    let tag = u32::from_le_bytes([hdr[5], hdr[6], hdr[7], hdr[8]]);
    let len = u32::from_le_bytes([hdr[9], hdr[10], hdr[11], hdr[12]]) as usize;
    payload.resize(len, 0);
    if len > 0 {
        stream.read_exact(payload)?;
    }
    set_quickack(stream);
    Ok((op, tag))
}

pub fn read_frame(stream: &mut TcpStream) -> Result<(u8, u32, Vec<u8>)> {
    let mut payload = Vec::new();
    let (op, tag) = read_frame_into(stream, &mut payload)?;
    Ok((op, tag, payload))
}

fn local_ipv4_of(stream: &TcpStream) -> Option<[u8; 4]> {
    match stream.local_addr().ok()? {
        SocketAddr::V4(v4) => Some(v4.ip().octets()),
        SocketAddr::V6(_) => None,
    }
}

const RDMA_BUF_BYTES: usize = 64 * 1024 * 1024;

pub struct WorkerLink<'a> {
    stream: &'a mut TcpStream,
    rdma: Option<&'a mut RdmaChannel>,
    tx_buf: Vec<u8>,
    wire_buf: Vec<u8>,
    rx_buf: Vec<u8>,
    world_size: usize,
}

impl<'a> WorkerLink<'a> {
    pub fn new(stream: &'a mut TcpStream, world_size: usize, rdma: Option<&'a mut RdmaChannel>) -> Self {
        Self {
            stream,
            rdma,
            tx_buf: Vec::with_capacity(65536),
            wire_buf: Vec::with_capacity(65536),
            rx_buf: Vec::with_capacity(65536),
            world_size,
        }
    }

    pub fn allreduce_sum(&mut self, local_vec: &mut [f32], tag: u32, codec: ReduceCodec) -> Result<()> {
        if self.world_size == 2 {
            if let Some(ref mut rdma) = self.rdma {
                if use_auto_bf16_rdma(codec, local_vec.len()) {
                    let need = 4 + local_vec.len() * 2;
                    if need <= rdma.buf_bytes() {
                        if let Some(n_bytes) = encode_bf16_vec_slice(local_vec, rdma.send_buf_mut()) {
                            let rtag = rdma.exchange(n_bytes, tag)?;
                            if rtag != tag {
                                return Err(anyhow!("rdma allreduce tag mismatch got={rtag} expected={tag}"));
                            }
                            decode_bf16_vec_add(&rdma.recv_buf()[..n_bytes], local_vec)?;
                            return Ok(());
                        }
                    }
                }
                let need = codec_wire_len(codec, local_vec.len());
                if need <= rdma.buf_bytes() {
                    if let Some(n_bytes) = encode_codec_to_slice(codec, local_vec, rdma.send_buf_mut()) {
                        let rtag = rdma.exchange(n_bytes, tag)?;
                        if rtag != tag {
                            return Err(anyhow!("rdma allreduce tag mismatch got={rtag} expected={tag}"));
                        }
                        decode_codec_add(codec, &rdma.recv_buf()[..n_bytes], local_vec)?;
                        return Ok(());
                    }
                }
            }
        }
        encode_codec_into(codec, local_vec, &mut self.wire_buf);
        write_frame_buf(self.stream, codec.op_code(), tag, &self.wire_buf, &mut self.tx_buf)?;
        let (op, rtag) = read_frame_into(self.stream, &mut self.rx_buf)?;
        if op == OP_ERROR {
            return Err(anyhow!("coordinator error: {}", String::from_utf8_lossy(&self.rx_buf)));
        }
        if rtag != tag {
            return Err(anyhow!("allreduce tag mismatch got={rtag} expected={tag}"));
        }
        let rcodec = ReduceCodec::from_op(op).unwrap_or(codec);
        if self.world_size == 2 {
            decode_codec_add(rcodec, &self.rx_buf, local_vec)?;
        } else {
            let mut tmp = Vec::with_capacity(local_vec.len());
            decode_codec_into(rcodec, &self.rx_buf, &mut tmp)?;
            let n = local_vec.len().min(tmp.len());
            local_vec[..n].copy_from_slice(&tmp[..n]);
        }
        Ok(())
    }
}

pub struct PeerChannel {
    pub addr: SocketAddr,
    pub cap: NodeCapability,
    stream: TcpStream,
    rdma: Option<RdmaChannel>,
    tx_buf: Vec<u8>,
    wire_buf: Vec<u8>,
    rx_buf: Vec<u8>,
}

impl PeerChannel {
    pub fn connect(addr: SocketAddr, local: &NodeCapability) -> Result<(Self, f64)> {
        let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(3))?;
        tune_socket(&stream);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(600)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
        let mut tx_buf = Vec::with_capacity(65536);
        let mut rx_buf = Vec::with_capacity(65536);
        let hello = serde_json::to_vec(local)?;
        write_frame_buf(&mut stream, OP_HELLO, 0, &hello, &mut tx_buf)?;
        let (op, _) = read_frame_into(&mut stream, &mut rx_buf)?;
        if op != OP_HELLO {
            return Err(anyhow!("unexpected hello reply op={op}"));
        }
        let remote_cap: NodeCapability = serde_json::from_slice(&rx_buf)?;
        let mut rdma: Option<RdmaChannel> = None;
        if local.rdma_available && remote_cap.rdma_available && RdmaChannel::is_compiled() {
            if let Some(mut ch) = RdmaChannel::init(local_ipv4_of(&stream), RDMA_BUF_BYTES) {
                let info_bytes = ch.local_info.to_bytes();
                if write_frame_buf(&mut stream, OP_RDMA_HANDSHAKE, 0, &info_bytes, &mut tx_buf).is_ok() {
                    if let Ok((rop, _)) = read_frame_into(&mut stream, &mut rx_buf) {
                        if rop == OP_RDMA_HANDSHAKE && rx_buf.len() >= 36 {
                            if let Ok(remote_info) = RdmaEndpointInfo::from_bytes(&rx_buf) {
                                if ch.connect(&remote_info).is_ok() {
                                    rdma = Some(ch);
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut rtt_min = f64::MAX;
        if let Some(ref mut rch) = rdma {
            let mut req = [0u8; 9];
            req[0] = OP_ALLREDUCE_F32;
            req[1..5].copy_from_slice(&4u32.to_le_bytes());
            req[5..9].copy_from_slice(&16u32.to_le_bytes());
            if write_frame_buf(&mut stream, OP_RDMA_BENCH, 0, &req, &mut tx_buf).is_ok() {
                for i in 0..16u32 {
                    let t0 = Instant::now();
                    if rch.exchange(20, i).is_ok() {
                        let us = t0.elapsed().as_secs_f64() * 1e6;
                        if i >= 4 && us < rtt_min {
                            rtt_min = us;
                        }
                    }
                }
                let _ = read_frame_into(&mut stream, &mut rx_buf);
            }
        }
        if rtt_min == f64::MAX {
            for i in 0..8u32 {
                let t0 = Instant::now();
                write_frame_buf(&mut stream, OP_PING, i, &[0u8; 16], &mut tx_buf)?;
                let _ = read_frame_into(&mut stream, &mut rx_buf)?;
                let us = t0.elapsed().as_secs_f64() * 1e6;
                if us < rtt_min {
                    rtt_min = us;
                }
            }
        }
        Ok((
            Self {
                addr,
                cap: remote_cap,
                stream,
                rdma,
                tx_buf,
                wire_buf: Vec::with_capacity(65536),
                rx_buf,
            },
            rtt_min,
        ))
    }

    pub fn has_rdma(&self) -> bool {
        self.rdma.is_some()
    }

    pub fn bench_rdma_allreduce(&mut self, dim: usize, iters: usize, codec: ReduceCodec) -> Result<(f64, usize)> {
        let Some(ref mut rch) = self.rdma else {
            return Err(anyhow!("rdma channel not active"));
        };
        let wire = codec_wire_len(codec, dim);
        if wire > rch.buf_bytes() {
            return Err(anyhow!("rdma bench payload exceeds buffer"));
        }
        let total_rounds = iters + 8;
        let mut req = [0u8; 9];
        req[0] = codec.op_code();
        req[1..5].copy_from_slice(&(dim as u32).to_le_bytes());
        req[5..9].copy_from_slice(&(total_rounds as u32).to_le_bytes());
        write_frame_buf(&mut self.stream, OP_RDMA_BENCH, 0, &req, &mut self.tx_buf)?;
        let mut buf = vec![0.5f32; dim];
        let mut t0 = Instant::now();
        for i in 0..total_rounds as u32 {
            if i == 8 {
                t0 = Instant::now();
            }
            let n_bytes = encode_codec_to_slice(codec, &buf, rch.send_buf_mut())
                .ok_or_else(|| anyhow!("rdma encode failed"))?;
            let rtag = rch.exchange(n_bytes, i)?;
            if rtag != i {
                return Err(anyhow!("rdma bench tag mismatch got={rtag} expected={i}"));
            }
            decode_codec_add(codec, &rch.recv_buf()[..n_bytes], &mut buf)?;
            buf[0] = 0.5;
        }
        let us = (t0.elapsed().as_secs_f64() * 1e6) / (iters.max(1) as f64);
        let _ = read_frame_into(&mut self.stream, &mut self.rx_buf)?;
        Ok((us, wire))
    }

    pub fn load_shard(&mut self, req: &ShardLoadReq) -> Result<ShardLoadResp> {
        let body = serde_json::to_vec(req)?;
        write_frame_buf(&mut self.stream, OP_LOAD_SHARD, 0, &body, &mut self.tx_buf)?;
        let (op, _) = read_frame_into(&mut self.stream, &mut self.rx_buf)?;
        if op == OP_ERROR {
            return Err(anyhow!("remote load_shard error: {}", String::from_utf8_lossy(&self.rx_buf)));
        }
        let resp: ShardLoadResp = serde_json::from_slice(&self.rx_buf)?;
        if !resp.ok {
            return Err(anyhow!(
                "remote load_shard failed: {}",
                resp.error.unwrap_or_else(|| "unknown error".into())
            ));
        }
        Ok(resp)
    }

    pub fn reset_state(&mut self) -> Result<()> {
        write_frame_buf(&mut self.stream, OP_RESET_STATE, 0, &[], &mut self.tx_buf)?;
        let (op, _) = read_frame_into(&mut self.stream, &mut self.rx_buf)?;
        if op == OP_ERROR {
            return Err(anyhow!("remote reset error: {}", String::from_utf8_lossy(&self.rx_buf)));
        }
        Ok(())
    }

    pub fn start_tp_forward(&mut self, req: &TpForwardReq) -> Result<()> {
        let body = serde_json::to_vec(req)?;
        write_frame_buf(&mut self.stream, OP_TP_FORWARD, 0, &body, &mut self.tx_buf)
    }

    pub fn finish_tp_forward(&mut self) -> Result<f64> {
        let (op, _) = read_frame_into(&mut self.stream, &mut self.rx_buf)?;
        if op == OP_ERROR {
            return Err(anyhow!("remote tp_forward error: {}", String::from_utf8_lossy(&self.rx_buf)));
        }
        if self.rx_buf.len() >= 8 {
            let ms = f64::from_le_bytes(self.rx_buf[0..8].try_into().unwrap());
            Ok(ms)
        } else {
            Ok(0.0)
        }
    }

    pub fn send_allreduce_frame(&mut self, local_vec: &[f32], tag: u32, codec: ReduceCodec) -> Result<usize> {
        encode_codec_into(codec, local_vec, &mut self.wire_buf);
        let bytes = self.wire_buf.len();
        write_frame_buf(&mut self.stream, codec.op_code(), tag, &self.wire_buf, &mut self.tx_buf)?;
        Ok(bytes)
    }

    pub fn recv_allreduce_add(&mut self, dst: &mut [f32], tag: u32, codec: ReduceCodec) -> Result<()> {
        let (op, rtag) = read_frame_into(&mut self.stream, &mut self.rx_buf)?;
        if op == OP_ERROR {
            return Err(anyhow!("remote allreduce error: {}", String::from_utf8_lossy(&self.rx_buf)));
        }
        if rtag != tag {
            return Err(anyhow!("allreduce tag mismatch got={rtag} expected={tag}"));
        }
        let rcodec = ReduceCodec::from_op(op).unwrap_or(codec);
        decode_codec_add(rcodec, &self.rx_buf, dst)
    }

    pub fn allreduce_sum(&mut self, local_vec: &mut [f32], layer_tag: u32, codec: ReduceCodec) -> Result<usize> {
        let bytes = self.send_allreduce_frame(local_vec, layer_tag, codec)?;
        self.recv_allreduce_add(local_vec, layer_tag, codec)?;
        Ok(bytes)
    }

    pub fn allreduce_tp_w2(&mut self, local_vec: &mut [f32], layer_tag: u32, codec: ReduceCodec) -> Result<usize> {
        if let Some(ref mut rdma) = self.rdma {
            if use_auto_bf16_rdma(codec, local_vec.len()) {
                let need = 4 + local_vec.len() * 2;
                if need <= rdma.buf_bytes() {
                    if let Some(n_bytes) = encode_bf16_vec_slice(local_vec, rdma.send_buf_mut()) {
                        let rtag = rdma.exchange(n_bytes, layer_tag)?;
                        if rtag != layer_tag {
                            return Err(anyhow!("rdma allreduce tag mismatch got={rtag} expected={layer_tag}"));
                        }
                        decode_bf16_vec_add(&rdma.recv_buf()[..n_bytes], local_vec)?;
                        return Ok(n_bytes);
                    }
                }
            }
            let need = codec_wire_len(codec, local_vec.len());
            if need <= rdma.buf_bytes() {
                if let Some(n_bytes) = encode_codec_to_slice(codec, local_vec, rdma.send_buf_mut()) {
                    let rtag = rdma.exchange(n_bytes, layer_tag)?;
                    if rtag != layer_tag {
                        return Err(anyhow!("rdma allreduce tag mismatch got={rtag} expected={layer_tag}"));
                    }
                    decode_codec_add(codec, &rdma.recv_buf()[..n_bytes], local_vec)?;
                    return Ok(n_bytes);
                }
            }
        }
        self.allreduce_sum(local_vec, layer_tag, codec)
    }

    pub fn pp_forward(
        &mut self,
        pos0: usize,
        n_tok: usize,
        hidden: &[f32],
        codec: ReduceCodec,
        out_hidden: &mut Vec<f32>,
    ) -> Result<PpForwardResp> {
        self.wire_buf.clear();
        self.wire_buf.extend_from_slice(&(pos0 as u32).to_le_bytes());
        self.wire_buf.extend_from_slice(&(n_tok as u32).to_le_bytes());
        self.wire_buf.push(codec.op_code());
        let mut enc = Vec::new();
        encode_codec_into(codec, hidden, &mut enc);
        self.wire_buf.extend_from_slice(&enc);
        write_frame_buf(&mut self.stream, OP_PP_FORWARD, pos0 as u32, &self.wire_buf, &mut self.tx_buf)?;
        let (op, _) = read_frame_into(&mut self.stream, &mut self.rx_buf)?;
        if op == OP_ERROR {
            return Err(anyhow!("remote pp_forward error: {}", String::from_utf8_lossy(&self.rx_buf)));
        }
        if self.rx_buf.len() < 14 {
            return Err(anyhow!("short pp_forward reply"));
        }
        let is_final = self.rx_buf[0] != 0;
        let next_token = i32::from_le_bytes(self.rx_buf[1..5].try_into().unwrap());
        let compute_ms = f64::from_le_bytes(self.rx_buf[5..13].try_into().unwrap());
        let rcodec = ReduceCodec::from_op(self.rx_buf[13]).unwrap_or(codec);
        if !is_final && self.rx_buf.len() > 14 {
            decode_codec_into(rcodec, &self.rx_buf[14..], out_hidden)?;
        }
        Ok(PpForwardResp { is_final, next_token, compute_ms })
    }

    pub fn tp_cmd_begin(&mut self, payload: &[u8]) -> Result<()> {
        write_frame_buf(&mut self.stream, OP_TP_CMD, 0, payload, &mut self.tx_buf)
    }

    pub fn tp_cmd_finish(&mut self) -> Result<()> {
        let (op, _) = read_frame_into(&mut self.stream, &mut self.rx_buf)?;
        if op == OP_ERROR {
            return Err(anyhow!("remote tp_cmd error: {}", String::from_utf8_lossy(&self.rx_buf)));
        }
        if op != OP_TP_CMD {
            return Err(anyhow!("unexpected tp_cmd reply op={op}"));
        }
        Ok(())
    }
}

pub fn allreduce_group(channels: &mut [PeerChannel], local_vec: &mut [f32], tag: u32, codec: ReduceCodec) -> Result<usize> {
    if channels.is_empty() {
        return Ok(0);
    }
    if channels.len() == 1 {
        return channels[0].allreduce_tp_w2(local_vec, tag, codec);
    }
    let mut bytes = 0usize;
    for ch in channels.iter_mut() {
        ch.recv_allreduce_add(local_vec, tag, codec)?;
    }
    for ch in channels.iter_mut() {
        bytes = ch.send_allreduce_frame(local_vec, tag, codec)?;
    }
    Ok(bytes)
}

pub fn spawn_rpc_server(
    bind_port: u16,
    local: NodeCapability,
    stop: Arc<std::sync::atomic::AtomicBool>,
) -> Result<u16> {
    spawn_rpc_server_with_handler(bind_port, local, Arc::new(NoopHandler), stop)
}

pub fn spawn_rpc_server_with_handler(
    bind_port: u16,
    local: NodeCapability,
    handler: Arc<dyn ClusterRpcHandler>,
    stop: Arc<std::sync::atomic::AtomicBool>,
) -> Result<u16> {
    let listener = TcpListener::bind(("0.0.0.0", bind_port))?;
    let actual_port = listener.local_addr()?.port();
    listener.set_nonblocking(true)?;
    std::thread::spawn(move || {
        while !stop.load(std::sync::atomic::Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let cap = local.clone();
                    let h = Arc::clone(&handler);
                    std::thread::spawn(move || {
                        let _ = stream.set_nonblocking(false);
                        tune_socket(&stream);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(600)));
                        let _ = handle_rpc_conn(&mut stream, &cap, h.as_ref());
                    });
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
    });
    Ok(actual_port)
}

fn handle_rpc_conn(
    stream: &mut TcpStream,
    local: &NodeCapability,
    handler: &dyn ClusterRpcHandler,
) -> Result<()> {
    let mut local_scratch: Vec<f32> = Vec::new();
    let mut tx_buf: Vec<u8> = Vec::with_capacity(65536);
    let mut rx_buf: Vec<u8> = Vec::with_capacity(65536);
    let mut wire_buf: Vec<u8> = Vec::with_capacity(65536);
    let mut hidden_in: Vec<f32> = Vec::new();
    let mut hidden_out: Vec<f32> = Vec::new();
    let mut world_size: usize = 2;
    let mut rdma: Option<RdmaChannel> = None;
    loop {
        let (op, tag) = match read_frame_into(stream, &mut rx_buf) {
            Ok(f) => f,
            Err(_) => return Ok(()),
        };
        match op {
            OP_HELLO => {
                let resp = serde_json::to_vec(local)?;
                write_frame_buf(stream, OP_HELLO, tag, &resp, &mut tx_buf)?;
            }
            OP_PING => {
                write_frame_buf(stream, OP_PING, tag, &rx_buf, &mut tx_buf)?;
            }
            OP_RDMA_HANDSHAKE => {
                rdma = None;
                let mut reply: Vec<u8> = Vec::new();
                if rx_buf.len() >= 36 && RdmaChannel::is_compiled() {
                    if let Ok(remote_info) = RdmaEndpointInfo::from_bytes(&rx_buf) {
                        if let Some(mut ch) = RdmaChannel::init(local_ipv4_of(stream), RDMA_BUF_BYTES) {
                            let info_b = ch.local_info.to_bytes();
                            if ch.connect(&remote_info).is_ok() {
                                reply.extend_from_slice(&info_b);
                                rdma = Some(ch);
                            }
                        }
                    }
                }
                write_frame_buf(stream, OP_RDMA_HANDSHAKE, tag, &reply, &mut tx_buf)?;
            }
            OP_RDMA_BENCH => {
                if rx_buf.len() < 9 || rdma.is_none() {
                    write_frame_buf(stream, OP_ERROR, tag, b"rdma bench unavailable", &mut tx_buf)?;
                    continue;
                }
                let codec = ReduceCodec::from_op(rx_buf[0]).unwrap_or(ReduceCodec::F16);
                let dim = u32::from_le_bytes(rx_buf[1..5].try_into().unwrap()) as usize;
                let rounds = u32::from_le_bytes(rx_buf[5..9].try_into().unwrap()) as usize;
                let rch = rdma.as_mut().unwrap();
                local_scratch.resize(dim, 0.25);
                let mut ok = true;
                for i in 0..rounds as u32 {
                    if let Some(nb) = encode_codec_to_slice(codec, &local_scratch, rch.send_buf_mut()) {
                        if rch.exchange(nb, i).is_err() {
                            ok = false;
                            break;
                        }
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    write_frame_buf(stream, OP_RDMA_BENCH, tag, &[], &mut tx_buf)?;
                } else {
                    write_frame_buf(stream, OP_ERROR, tag, b"rdma bench exchange failed", &mut tx_buf)?;
                }
            }
            OP_ALLREDUCE_F32 | OP_ALLREDUCE_F16 | OP_ALLREDUCE_Q8 => {
                let codec = ReduceCodec::from_op(op).unwrap_or(ReduceCodec::F32);
                decode_codec_into(codec, &rx_buf, &mut local_scratch)?;
                for v in &mut local_scratch {
                    *v = 0.25;
                }
                encode_codec_into(codec, &local_scratch, &mut wire_buf);
                write_frame_buf(stream, op, tag, &wire_buf, &mut tx_buf)?;
            }
            OP_SHARD_MATVEC => {
                write_frame_buf(stream, OP_SHARD_MATVEC, tag, &rx_buf, &mut tx_buf)?;
            }
            OP_LOAD_SHARD => {
                match serde_json::from_slice::<ShardLoadReq>(&rx_buf) {
                    Ok(req) => {
                        world_size = req.world_size.max(1);
                        match handler.on_load_shard(&req) {
                            Ok(resp) => {
                                let b = serde_json::to_vec(&resp)?;
                                write_frame_buf(stream, OP_LOAD_SHARD, tag, &b, &mut tx_buf)?;
                            }
                            Err(e) => {
                                let msg = format!("{e:#}");
                                write_frame_buf(stream, OP_ERROR, tag, msg.as_bytes(), &mut tx_buf)?;
                            }
                        }
                    }
                    Err(e) => {
                        let msg = format!("bad load_shard json: {e}");
                        write_frame_buf(stream, OP_ERROR, tag, msg.as_bytes(), &mut tx_buf)?;
                    }
                }
            }
            OP_RESET_STATE => match handler.on_reset() {
                Ok(()) => write_frame_buf(stream, OP_RESET_STATE, tag, &[], &mut tx_buf)?,
                Err(e) => {
                    let msg = format!("{e:#}");
                    write_frame_buf(stream, OP_ERROR, tag, msg.as_bytes(), &mut tx_buf)?;
                }
            },
            OP_TP_FORWARD => match serde_json::from_slice::<TpForwardReq>(&rx_buf) {
                Ok(req) => {
                    let mut link = WorkerLink::new(stream, world_size, rdma.as_mut());
                    match handler.on_tp_forward(&req, &mut link) {
                        Ok(ms) => {
                            write_frame_buf(stream, OP_TP_FORWARD, tag, &ms.to_le_bytes(), &mut tx_buf)?;
                        }
                        Err(e) => {
                            let msg = format!("{e:#}");
                            write_frame_buf(stream, OP_ERROR, tag, msg.as_bytes(), &mut tx_buf)?;
                        }
                    }
                }
                Err(e) => {
                    let msg = format!("bad tp_forward json: {e}");
                    write_frame_buf(stream, OP_ERROR, tag, msg.as_bytes(), &mut tx_buf)?;
                }
            },
            OP_PP_FORWARD => {
                if rx_buf.len() < 9 {
                    write_frame_buf(stream, OP_ERROR, tag, b"short pp_forward", &mut tx_buf)?;
                    continue;
                }
                let pos0 = u32::from_le_bytes(rx_buf[0..4].try_into().unwrap()) as usize;
                let n_tok = u32::from_le_bytes(rx_buf[4..8].try_into().unwrap()) as usize;
                let codec = ReduceCodec::from_op(rx_buf[8]).unwrap_or(ReduceCodec::F16);
                if let Err(e) = decode_codec_into(codec, &rx_buf[9..], &mut hidden_in) {
                    let msg = format!("pp decode error: {e:#}");
                    write_frame_buf(stream, OP_ERROR, tag, msg.as_bytes(), &mut tx_buf)?;
                    continue;
                }
                hidden_out.clear();
                match handler.on_pp_forward(pos0, n_tok, &hidden_in, codec, &mut hidden_out) {
                    Ok(resp) => {
                        wire_buf.clear();
                        wire_buf.push(if resp.is_final { 1 } else { 0 });
                        wire_buf.extend_from_slice(&resp.next_token.to_le_bytes());
                        wire_buf.extend_from_slice(&resp.compute_ms.to_le_bytes());
                        wire_buf.push(codec.op_code());
                        if !resp.is_final {
                            let mut enc = Vec::new();
                            encode_codec_into(codec, &hidden_out, &mut enc);
                            wire_buf.extend_from_slice(&enc);
                        }
                        write_frame_buf(stream, OP_PP_FORWARD, tag, &wire_buf, &mut tx_buf)?;
                    }
                    Err(e) => {
                        let msg = format!("{e:#}");
                        write_frame_buf(stream, OP_ERROR, tag, msg.as_bytes(), &mut tx_buf)?;
                    }
                }
            }
            OP_TP_CMD => {
                let mut link = WorkerLink::new(stream, world_size, rdma.as_mut());
                match handler.on_tp_cmd(&rx_buf, &mut link) {
                    Ok(()) => write_frame_buf(stream, OP_TP_CMD, tag, &[], &mut tx_buf)?,
                    Err(e) => {
                        let msg = format!("{e:#}");
                        write_frame_buf(stream, OP_ERROR, tag, msg.as_bytes(), &mut tx_buf)?;
                    }
                }
            }
            OP_SHUTDOWN => {
                let _ = write_frame_buf(stream, OP_SHUTDOWN, tag, &[], &mut tx_buf);
                return Ok(());
            }
            _ => return Ok(()),
        }
    }
}
