use anyhow::{anyhow, Result};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::time::{Duration, Instant};
use crate::discovery::NodeCapability;

pub const OP_HELLO: u8 = 1;
pub const OP_PING: u8 = 2;
pub const OP_ALLREDUCE_F32: u8 = 3;
pub const OP_ALLREDUCE_F16: u8 = 4;
pub const OP_ALLREDUCE_Q8: u8 = 5;
pub const OP_SHARD_MATVEC: u8 = 6;

const FRAME_MAGIC: [u8; 4] = *b"RADP";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "fp32",
            Self::F16 => "fp16",
            Self::Q8Block32 => "q8-delta",
        }
    }
}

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

pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as i32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let v = (mant as f32) * 2.0f32.powi(-24);
            if sign != 0 { -v } else { v }
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        let e = ((exp - 15 + 127) as u32) << 23;
        f32::from_bits(sign | e | (mant << 13))
    }
}

pub fn encode_q8_block32(src: &[f32]) -> Vec<u8> {
    let n = src.len();
    let nblk = (n + 31) / 32;
    let mut out = Vec::with_capacity(4 + nblk * 34);
    out.extend_from_slice(&(n as u32).to_le_bytes());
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
        let scale = if amax > 1e-12 { amax / 127.0 } else { 0.0 };
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        out.extend_from_slice(&f32_to_f16_bits(scale).to_le_bytes());
        for i in 0..32 {
            let q = if off + i < end {
                (src[off + i] * inv).round().clamp(-127.0, 127.0) as i8
            } else {
                0i8
            };
            out.push(q as u8);
        }
    }
    out
}

pub fn decode_q8_block32(buf: &[u8]) -> Result<Vec<f32>> {
    if buf.len() < 4 {
        return Err(anyhow!("short q8 payload"));
    }
    let n = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    let nblk = (n + 31) / 32;
    if buf.len() < 4 + nblk * 34 {
        return Err(anyhow!("truncated q8 payload"));
    }
    let mut out = vec![0.0f32; n];
    let mut pos = 4usize;
    for b in 0..nblk {
        let scale = f16_bits_to_f32(u16::from_le_bytes([buf[pos], buf[pos + 1]]));
        pos += 2;
        let off = b * 32;
        let end = (off + 32).min(n);
        for i in 0..32 {
            let q = buf[pos + i] as i8;
            if off + i < end {
                out[off + i] = (q as f32) * scale;
            }
        }
        pos += 32;
    }
    Ok(out)
}

pub fn encode_f16_vec(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + src.len() * 2);
    out.extend_from_slice(&(src.len() as u32).to_le_bytes());
    for &v in src {
        out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
    out
}

pub fn decode_f16_vec(buf: &[u8]) -> Result<Vec<f32>> {
    if buf.len() < 4 {
        return Err(anyhow!("short f16 payload"));
    }
    let n = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    if buf.len() < 4 + n * 2 {
        return Err(anyhow!("truncated f16 payload"));
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let p = 4 + i * 2;
        out.push(f16_bits_to_f32(u16::from_le_bytes([buf[p], buf[p + 1]])));
    }
    Ok(out)
}

pub fn encode_f32_vec(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + src.len() * 4);
    out.extend_from_slice(&(src.len() as u32).to_le_bytes());
    for &v in src {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn decode_f32_vec(buf: &[u8]) -> Result<Vec<f32>> {
    if buf.len() < 4 {
        return Err(anyhow!("short f32 payload"));
    }
    let n = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    if buf.len() < 4 + n * 4 {
        return Err(anyhow!("truncated f32 payload"));
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let p = 4 + i * 4;
        out.push(f32::from_le_bytes([buf[p], buf[p + 1], buf[p + 2], buf[p + 3]]));
    }
    Ok(out)
}

pub fn write_frame(stream: &mut TcpStream, op: u8, tag: u32, payload: &[u8]) -> Result<()> {
    let mut hdr = [0u8; 13];
    hdr[0..4].copy_from_slice(&FRAME_MAGIC);
    hdr[4] = op;
    hdr[5..9].copy_from_slice(&tag.to_le_bytes());
    hdr[9..13].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    stream.write_all(&hdr)?;
    if !payload.is_empty() {
        stream.write_all(payload)?;
    }
    Ok(())
}

pub fn read_frame(stream: &mut TcpStream) -> Result<(u8, u32, Vec<u8>)> {
    let mut hdr = [0u8; 13];
    stream.read_exact(&mut hdr)?;
    if hdr[0..4] != FRAME_MAGIC {
        return Err(anyhow!("invalid cluster frame magic"));
    }
    let op = hdr[4];
    let tag = u32::from_le_bytes([hdr[5], hdr[6], hdr[7], hdr[8]]);
    let len = u32::from_le_bytes([hdr[9], hdr[10], hdr[11], hdr[12]]) as usize;
    let mut payload = vec![0u8; len];
    if len > 0 {
        stream.read_exact(&mut payload)?;
    }
    Ok((op, tag, payload))
}

pub struct PeerChannel {
    pub addr: SocketAddr,
    pub cap: NodeCapability,
    stream: TcpStream,
}

impl PeerChannel {
    pub fn connect(addr: SocketAddr, local: &NodeCapability) -> Result<(Self, f64)> {
        let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(3))?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
        let hello = serde_json::to_vec(local)?;
        write_frame(&mut stream, OP_HELLO, 0, &hello)?;
        let (op, _, payload) = read_frame(&mut stream)?;
        if op != OP_HELLO {
            return Err(anyhow!("unexpected hello reply op={op}"));
        }
        let remote_cap: NodeCapability = serde_json::from_slice(&payload)?;
        let mut rtt_min = f64::MAX;
        for i in 0..8u32 {
            let t0 = Instant::now();
            write_frame(&mut stream, OP_PING, i, &[0u8; 16])?;
            let _ = read_frame(&mut stream)?;
            let us = t0.elapsed().as_secs_f64() * 1e6;
            if us < rtt_min {
                rtt_min = us;
            }
        }
        Ok((Self { addr, cap: remote_cap, stream }, rtt_min))
    }

    pub fn allreduce_sum(&mut self, local_vec: &mut [f32], layer_tag: u32, codec: ReduceCodec) -> Result<usize> {
        let wire = match codec {
            ReduceCodec::F32 => encode_f32_vec(local_vec),
            ReduceCodec::F16 => encode_f16_vec(local_vec),
            ReduceCodec::Q8Block32 => encode_q8_block32(local_vec),
        };
        let bytes = wire.len();
        write_frame(&mut self.stream, codec.op_code(), layer_tag, &wire)?;
        let (_, _, reply) = read_frame(&mut self.stream)?;
        let remote = match codec {
            ReduceCodec::F32 => decode_f32_vec(&reply)?,
            ReduceCodec::F16 => decode_f16_vec(&reply)?,
            ReduceCodec::Q8Block32 => decode_q8_block32(&reply)?,
        };
        for (a, &b) in local_vec.iter_mut().zip(remote.iter()) {
            *a += b;
        }
        Ok(bytes)
    }
}

pub fn spawn_rpc_server(
    bind_port: u16,
    local: NodeCapability,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> Result<u16> {
    let listener = TcpListener::bind(("0.0.0.0", bind_port))?;
    let actual_port = listener.local_addr()?.port();
    listener.set_nonblocking(true)?;
    std::thread::spawn(move || {
        while !stop.load(std::sync::atomic::Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let cap = local.clone();
                    std::thread::spawn(move || {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_nodelay(true);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
                        let _ = handle_rpc_conn(&mut stream, &cap);
                    });
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(_) => break,
            }
        }
    });
    Ok(actual_port)
}

fn handle_rpc_conn(stream: &mut TcpStream, local: &NodeCapability) -> Result<()> {
    let mut local_scratch: Vec<f32> = Vec::new();
    loop {
        let (op, tag, payload) = match read_frame(stream) {
            Ok(f) => f,
            Err(_) => return Ok(()),
        };
        match op {
            OP_HELLO => {
                let resp = serde_json::to_vec(local)?;
                write_frame(stream, OP_HELLO, tag, &resp)?;
            }
            OP_PING => {
                write_frame(stream, OP_PING, tag, &payload)?;
            }
            OP_ALLREDUCE_F32 => {
                let v = decode_f32_vec(&payload)?;
                if local_scratch.len() != v.len() {
                    local_scratch.resize(v.len(), 0.25);
                }
                let reply = encode_f32_vec(&local_scratch);
                write_frame(stream, OP_ALLREDUCE_F32, tag, &reply)?;
            }
            OP_ALLREDUCE_F16 => {
                let v = decode_f16_vec(&payload)?;
                if local_scratch.len() != v.len() {
                    local_scratch.resize(v.len(), 0.25);
                }
                let reply = encode_f16_vec(&local_scratch);
                write_frame(stream, OP_ALLREDUCE_F16, tag, &reply)?;
            }
            OP_ALLREDUCE_Q8 => {
                let v = decode_q8_block32(&payload)?;
                if local_scratch.len() != v.len() {
                    local_scratch.resize(v.len(), 0.25);
                }
                let reply = encode_q8_block32(&local_scratch);
                write_frame(stream, OP_ALLREDUCE_Q8, tag, &reply)?;
            }
            OP_SHARD_MATVEC => {
                write_frame(stream, OP_SHARD_MATVEC, tag, &payload)?;
            }
            _ => return Ok(()),
        }
    }
}
