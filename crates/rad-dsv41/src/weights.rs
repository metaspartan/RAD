use anyhow::{anyhow, Result};
use rad_cuda::comm::Tp2Comm;
use rad_cuda::{CudaBuf, CudaFail};
use crate::config::DeepseekV41Config;
use crate::safetensors::SafetensorsIndex;

pub fn exl3_halves(bits: usize) -> usize {
    if bits >= 200 {
        bits - 200
    } else if bits >= 100 {
        bits - 100
    } else {
        bits * 2
    }
}

pub struct Exl3Linear {
    pub trellis: CudaBuf,
    pub suh: CudaBuf,
    pub svh: CudaBuf,
    pub k: usize,
    pub n: usize,
    pub bits: usize,
}

impl Exl3Linear {
    #[inline]
    pub fn is_fp8(&self) -> bool {
        self.bits == 0
    }

    #[inline]
    pub fn is_fp4(&self) -> bool {
        self.bits == 1
    }

    #[inline]
    pub fn suh_or_null(&self) -> *const core::ffi::c_void {
        if self.bits < 2 {
            std::ptr::null()
        } else {
            self.suh.ptr
        }
    }
}

fn buf_from_slice(bytes: &[u8]) -> Result<CudaBuf> {
    let mut b = CudaBuf::new(bytes.len().max(16)).map_err(CudaFail)?;
    if !bytes.is_empty() {
        b.copy_from(bytes, None).map_err(CudaFail)?;
    }
    Ok(b)
}

fn slice_fp8_col_shard(w: &[u8], sc: &[u8], k: usize, n: usize, rank: usize, world: usize) -> Result<(Vec<u8>, Vec<u8>, usize)> {
    let n_local = n / world;
    if (n_local % 32) != 0 {
        return Err(anyhow!("fp8 col shard n_local={n_local} not multiple of 32"));
    }
    let w_off = rank * n_local * k;
    let s_rows = n_local / 32;
    let s_cols = k / 32;
    let s_off = rank * s_rows * s_cols;
    Ok((
        w[w_off..w_off + n_local * k].to_vec(),
        sc[s_off..s_off + s_rows * s_cols].to_vec(),
        n_local,
    ))
}

fn slice_fp8_row_shard(w: &[u8], sc: &[u8], k: usize, n: usize, rank: usize, world: usize) -> Result<(Vec<u8>, Vec<u8>, usize)> {
    let k_local = k / world;
    if (k_local % 32) != 0 {
        return Err(anyhow!("fp8 row shard k_local={k_local} not multiple of 32"));
    }
    let mut w_out = Vec::with_capacity(n * k_local);
    let k_off = rank * k_local;
    for r in 0..n {
        let base = r * k + k_off;
        w_out.extend_from_slice(&w[base..base + k_local]);
    }
    let s_rows = n / 32;
    let s_cols = k / 32;
    let s_cols_l = k_local / 32;
    let s_off = rank * s_cols_l;
    let mut s_out = Vec::with_capacity(s_rows * s_cols_l);
    for sr in 0..s_rows {
        let base = sr * s_cols + s_off;
        s_out.extend_from_slice(&sc[base..base + s_cols_l]);
    }
    Ok((w_out, s_out, k_local))
}

fn slice_fp4_col_shard(w: &[u8], sc: &[u8], k: usize, n: usize, rank: usize, world: usize) -> Result<(Vec<u8>, Vec<u8>, usize)> {
    let n_local = n / world;
    let kb = k / 2;
    let sb = k / 32;
    let w_off = rank * n_local * kb;
    let s_off = rank * n_local * sb;
    Ok((
        w[w_off..w_off + n_local * kb].to_vec(),
        sc[s_off..s_off + n_local * sb].to_vec(),
        n_local,
    ))
}

fn slice_fp4_row_shard(w: &[u8], sc: &[u8], k: usize, n: usize, rank: usize, world: usize) -> Result<(Vec<u8>, Vec<u8>, usize)> {
    let k_local = k / world;
    if (k_local % 32) != 0 {
        return Err(anyhow!("fp4 row shard k_local={k_local} not multiple of 32"));
    }
    let kb = k / 2;
    let kb_l = k_local / 2;
    let kb_off = rank * kb_l;
    let mut w_out = Vec::with_capacity(n * kb_l);
    for r in 0..n {
        let base = r * kb + kb_off;
        w_out.extend_from_slice(&w[base..base + kb_l]);
    }
    let sb = k / 32;
    let sb_l = k_local / 32;
    let sb_off = rank * sb_l;
    let mut s_out = Vec::with_capacity(n * sb_l);
    for r in 0..n {
        let base = r * sb + sb_off;
        s_out.extend_from_slice(&sc[base..base + sb_l]);
    }
    Ok((w_out, s_out, k_local))
}

fn slice_col_shard(
    trel_all: &[u8],
    suh_all: &[u8],
    svh_all: &[u8],
    k: usize,
    n: usize,
    bits: usize,
    rank: usize,
    world: usize,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>, usize)> {
    let n_local = n / world;
    if n_local % 128 != 0 {
        return Err(anyhow!("col shard n_local={n_local} not multiple of 128"));
    }
    let k_tiles = k / 16;
    let n_tiles = n / 16;
    let n_tiles_local = n_local / 16;
    let n_tile_start = rank * n_tiles_local;
    let tile_bytes = exl3_halves(bits) * 8 * 2;
    let mut trel_host = vec![0u8; k_tiles * n_tiles_local * tile_bytes];
    for kt in 0..k_tiles {
        let src_off = (kt * n_tiles + n_tile_start) * tile_bytes;
        let dst_off = kt * n_tiles_local * tile_bytes;
        let row_len = n_tiles_local * tile_bytes;
        trel_host[dst_off..dst_off + row_len].copy_from_slice(&trel_all[src_off..src_off + row_len]);
    }
    let svh_off = rank * n_local * 2;
    Ok((
        trel_host,
        suh_all.to_vec(),
        svh_all[svh_off..svh_off + n_local * 2].to_vec(),
        n_local,
    ))
}

fn slice_row_shard(
    trel_all: &[u8],
    suh_all: &[u8],
    svh_all: &[u8],
    k: usize,
    n: usize,
    bits: usize,
    rank: usize,
    world: usize,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>, usize)> {
    let k_local = k / world;
    if k_local % 128 != 0 {
        return Err(anyhow!("row shard k_local={k_local} not multiple of 128"));
    }
    let k_tiles_local = k_local / 16;
    let n_tiles = n / 16;
    let tile_bytes = exl3_halves(bits) * 8 * 2;
    let shard_bytes = k_tiles_local * n_tiles * tile_bytes;
    let src_off = rank * shard_bytes;
    let suh_off = rank * k_local * 2;
    Ok((
        trel_all[src_off..src_off + shard_bytes].to_vec(),
        suh_all[suh_off..suh_off + k_local * 2].to_vec(),
        svh_all.to_vec(),
        k_local,
    ))
}

fn read_fp8_or_fp4(idx: &mut SafetensorsIndex, prefix: &str) -> Result<Option<(Vec<u8>, Vec<u8>, usize, usize, usize)>> {
    if idx.is_fp8_linear(prefix) {
        let (wm, wb) = idx.get_tensor(&format!("{prefix}.weight"))?;
        let (n, k) = (wm.shape[0], wm.shape[1]);
        let w = wb.to_vec();
        let sc = idx.get_tensor(&format!("{prefix}.scale"))?.1.to_vec();
        return Ok(Some((w, sc, k, n, 0)));
    }
    if idx.is_fp4_linear(prefix) {
        let (wm, wb) = idx.get_tensor(&format!("{prefix}.weight"))?;
        let (n, k_half) = (wm.shape[0], wm.shape[1]);
        let w = wb.to_vec();
        let sc = idx.get_tensor(&format!("{prefix}.scale"))?.1.to_vec();
        return Ok(Some((w, sc, k_half * 2, n, 1)));
    }
    Ok(None)
}

impl Exl3Linear {
    pub fn send_raw(comm: &mut Tp2Comm, trel: &[u8], suh: &[u8], svh: &[u8], k: usize, n: usize, bits: usize) -> Result<()> {
        comm.send_u64_slice(&[k as u64, n as u64, bits as u64])?;
        comm.send_bytes(trel)?;
        comm.send_bytes(suh)?;
        comm.send_bytes(svh)?;
        Ok(())
    }

    pub fn recv(comm: &mut Tp2Comm) -> Result<Self> {
        let meta = comm.recv_u64_slice()?;
        let (k, n, bits) = (meta[0] as usize, meta[1] as usize, meta[2] as usize);
        let trel = comm.recv_bytes()?;
        let suh = comm.recv_bytes()?;
        let svh = comm.recv_bytes()?;
        Ok(Self {
            trellis: buf_from_slice(&trel)?,
            suh: buf_from_slice(&suh)?,
            svh: buf_from_slice(&svh)?,
            k,
            n,
            bits,
        })
    }

    pub fn load_replicated(
        idx: Option<&mut SafetensorsIndex>,
        prefix: &str,
        comm: &mut Tp2Comm,
    ) -> Result<Self> {
        let world = comm.world_size();
        if world > 1 && comm.rank != 0 {
            return Self::recv(comm);
        }
        let idx = idx.ok_or_else(|| anyhow!("rank 0 missing safetensors index"))?;
        if let Some((w, sc, k, n, bits)) = read_fp8_or_fp4(idx, prefix)? {
            let dummy = [0u8; 16];
            if world > 1 {
                Self::send_raw(comm, &w, &sc, &dummy, k, n, bits)?;
            }
            return Ok(Self {
                trellis: buf_from_slice(&w)?,
                suh: buf_from_slice(&sc)?,
                svh: buf_from_slice(&dummy)?,
                k,
                n,
                bits,
            });
        }
        let (k, n, bits) = idx.exl3_shape_and_bits(prefix)?;
        let trel = idx.get_tensor(&format!("{prefix}.trellis"))?.1.to_vec();
        let suh = idx.get_tensor(&format!("{prefix}.suh"))?.1.to_vec();
        let svh = idx.get_tensor(&format!("{prefix}.svh"))?.1.to_vec();
        if world > 1 {
            Self::send_raw(comm, &trel, &suh, &svh, k, n, bits)?;
        }
        Ok(Self {
            trellis: buf_from_slice(&trel)?,
            suh: buf_from_slice(&suh)?,
            svh: buf_from_slice(&svh)?,
            k,
            n,
            bits,
        })
    }

    pub fn load_col_shard(
        idx: Option<&mut SafetensorsIndex>,
        prefix: &str,
        comm: &mut Tp2Comm,
    ) -> Result<Self> {
        let world = comm.world_size();
        if world <= 1 {
            return Self::load_replicated(idx, prefix, comm);
        }
        if comm.rank != 0 {
            return Self::recv(comm);
        }
        let idx = idx.ok_or_else(|| anyhow!("rank 0 missing safetensors index"))?;
        if let Some((w_all, sc_all, k, n, bits)) = read_fp8_or_fp4(idx, prefix)? {
            let dummy = [0u8; 16];
            let (w0, s0, nl) = if bits == 0 {
                slice_fp8_col_shard(&w_all, &sc_all, k, n, 0, world)?
            } else {
                slice_fp4_col_shard(&w_all, &sc_all, k, n, 0, world)?
            };
            let (w1, s1, _) = if bits == 0 {
                slice_fp8_col_shard(&w_all, &sc_all, k, n, 1, world)?
            } else {
                slice_fp4_col_shard(&w_all, &sc_all, k, n, 1, world)?
            };
            Self::send_raw(comm, &w1, &s1, &dummy, k, nl, bits)?;
            return Ok(Self {
                trellis: buf_from_slice(&w0)?,
                suh: buf_from_slice(&s0)?,
                svh: buf_from_slice(&dummy)?,
                k,
                n: nl,
                bits,
            });
        }
        let (k, n, bits) = idx.exl3_shape_and_bits(prefix)?;
        let trel_all = idx.get_tensor(&format!("{prefix}.trellis"))?.1.to_vec();
        let suh_all = idx.get_tensor(&format!("{prefix}.suh"))?.1.to_vec();
        let svh_all = idx.get_tensor(&format!("{prefix}.svh"))?.1.to_vec();
        let (t0, su0, sv0, nl) = slice_col_shard(&trel_all, &suh_all, &svh_all, k, n, bits, 0, world)?;
        let (t1, su1, sv1, _) = slice_col_shard(&trel_all, &suh_all, &svh_all, k, n, bits, 1, world)?;
        Self::send_raw(comm, &t1, &su1, &sv1, k, nl, bits)?;
        Ok(Self {
            trellis: buf_from_slice(&t0)?,
            suh: buf_from_slice(&su0)?,
            svh: buf_from_slice(&sv0)?,
            k,
            n: nl,
            bits,
        })
    }

    pub fn load_row_shard(
        idx: Option<&mut SafetensorsIndex>,
        prefix: &str,
        comm: &mut Tp2Comm,
    ) -> Result<Self> {
        let world = comm.world_size();
        if world <= 1 {
            return Self::load_replicated(idx, prefix, comm);
        }
        if comm.rank != 0 {
            return Self::recv(comm);
        }
        let idx = idx.ok_or_else(|| anyhow!("rank 0 missing safetensors index"))?;
        if let Some((w_all, sc_all, k, n, bits)) = read_fp8_or_fp4(idx, prefix)? {
            let dummy = [0u8; 16];
            let (w0, s0, kl) = if bits == 0 {
                slice_fp8_row_shard(&w_all, &sc_all, k, n, 0, world)?
            } else {
                slice_fp4_row_shard(&w_all, &sc_all, k, n, 0, world)?
            };
            let (w1, s1, _) = if bits == 0 {
                slice_fp8_row_shard(&w_all, &sc_all, k, n, 1, world)?
            } else {
                slice_fp4_row_shard(&w_all, &sc_all, k, n, 1, world)?
            };
            Self::send_raw(comm, &w1, &s1, &dummy, kl, n, bits)?;
            return Ok(Self {
                trellis: buf_from_slice(&w0)?,
                suh: buf_from_slice(&s0)?,
                svh: buf_from_slice(&dummy)?,
                k: kl,
                n,
                bits,
            });
        }
        let (k, n, bits) = idx.exl3_shape_and_bits(prefix)?;
        let trel_all = idx.get_tensor(&format!("{prefix}.trellis"))?.1.to_vec();
        let suh_all = idx.get_tensor(&format!("{prefix}.suh"))?.1.to_vec();
        let svh_all = idx.get_tensor(&format!("{prefix}.svh"))?.1.to_vec();
        let (t0, su0, sv0, kl) = slice_row_shard(&trel_all, &suh_all, &svh_all, k, n, bits, 0, world)?;
        let (t1, su1, sv1, _) = slice_row_shard(&trel_all, &suh_all, &svh_all, k, n, bits, 1, world)?;
        Self::send_raw(comm, &t1, &su1, &sv1, kl, n, bits)?;
        Ok(Self {
            trellis: buf_from_slice(&t0)?,
            suh: buf_from_slice(&su0)?,
            svh: buf_from_slice(&sv0)?,
            k: kl,
            n,
            bits,
        })
    }

    pub fn load_wo_a_group(
        idx: Option<&mut SafetensorsIndex>,
        base_prefix: &str,
        g0: usize,
        g1: usize,
        n_groups: usize,
        comm: &mut Tp2Comm,
    ) -> Result<Self> {
        let p0 = format!("{base_prefix}.slice.{g0}");
        let p1 = format!("{base_prefix}.slice.{g1}");
        let world = comm.world_size();
        if world > 1 && comm.rank != 0 {
            return Self::recv(comm);
        }
        let idx = idx.ok_or_else(|| anyhow!("rank 0 missing safetensors index"))?;
        if idx.contains(&format!("{p0}.trellis")) || idx.is_fp8_linear(&p0) {
            return Self::load_rank_only(Some(idx), &p0, &p1, comm);
        }
        let (wm, wb) = idx.get_tensor(&format!("{base_prefix}.weight"))?;
        let (n_tot, k) = (wm.shape[0], wm.shape[1]);
        let n_g = n_tot / n_groups;
        let w_all = wb.to_vec();
        let sc_all = idx.get_tensor(&format!("{base_prefix}.scale"))?.1.to_vec();
        let s_rows_g = n_g / 32;
        let s_cols = k / 32;
        let dummy = [0u8; 16];
        if world > 1 {
            let w1 = &w_all[g1 * n_g * k..(g1 + 1) * n_g * k];
            let s1 = &sc_all[g1 * s_rows_g * s_cols..(g1 + 1) * s_rows_g * s_cols];
            Self::send_raw(comm, w1, s1, &dummy, k, n_g, 0)?;
        }
        let w0 = &w_all[g0 * n_g * k..(g0 + 1) * n_g * k];
        let s0 = &sc_all[g0 * s_rows_g * s_cols..(g0 + 1) * s_rows_g * s_cols];
        Ok(Self {
            trellis: buf_from_slice(w0)?,
            suh: buf_from_slice(s0)?,
            svh: buf_from_slice(&dummy)?,
            k,
            n: n_g,
            bits: 0,
        })
    }

    pub fn load_rank_only(
        idx: Option<&mut SafetensorsIndex>,
        prefix_r0: &str,
        prefix_r1: &str,
        comm: &mut Tp2Comm,
    ) -> Result<Self> {
        let world = comm.world_size();
        if world <= 1 {
            return Self::load_replicated(idx, prefix_r0, comm);
        }
        if comm.rank != 0 {
            return Self::recv(comm);
        }
        let idx = idx.ok_or_else(|| anyhow!("rank 0 missing safetensors index"))?;
        if let Some((w1, s1, k1, n1, b1)) = read_fp8_or_fp4(idx, prefix_r1)? {
            let dummy = [0u8; 16];
            Self::send_raw(comm, &w1, &s1, &dummy, k1, n1, b1)?;
            let (w0, s0, k0, n0, b0) = read_fp8_or_fp4(idx, prefix_r0)?
                .ok_or_else(|| anyhow!("expected fp8/fp4 for {prefix_r0}"))?;
            return Ok(Self {
                trellis: buf_from_slice(&w0)?,
                suh: buf_from_slice(&s0)?,
                svh: buf_from_slice(&dummy)?,
                k: k0,
                n: n0,
                bits: b0,
            });
        }
        let (k1, n1, b1) = idx.exl3_shape_and_bits(prefix_r1)?;
        let t1 = idx.get_tensor(&format!("{prefix_r1}.trellis"))?.1.to_vec();
        let su1 = idx.get_tensor(&format!("{prefix_r1}.suh"))?.1.to_vec();
        let sv1 = idx.get_tensor(&format!("{prefix_r1}.svh"))?.1.to_vec();
        Self::send_raw(comm, &t1, &su1, &sv1, k1, n1, b1)?;

        let (k0, n0, b0) = idx.exl3_shape_and_bits(prefix_r0)?;
        let t0 = idx.get_tensor(&format!("{prefix_r0}.trellis"))?.1.to_vec();
        let su0 = idx.get_tensor(&format!("{prefix_r0}.suh"))?.1.to_vec();
        let sv0 = idx.get_tensor(&format!("{prefix_r0}.svh"))?.1.to_vec();
        Ok(Self {
            trellis: buf_from_slice(&t0)?,
            suh: buf_from_slice(&su0)?,
            svh: buf_from_slice(&sv0)?,
            k: k0,
            n: n0,
            bits: b0,
        })
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    let s = ((bits >> 15) as u32) << 31;
    let e = ((bits >> 10) & 0x1f) as u32;
    let m = (bits & 0x3ff) as u32;
    if e == 0 {
        if m == 0 {
            return f32::from_bits(s);
        }
        let mut mm = m;
        let mut ee = 127u32 - 14u32;
        while (mm & 0x400) == 0 {
            mm <<= 1;
            ee -= 1;
        }
        return f32::from_bits(s | (ee << 23) | ((mm & 0x3ff) << 13));
    }
    if e == 31 {
        return f32::from_bits(s | (0xff << 23) | (m << 13));
    }
    f32::from_bits(s | ((e + 112) << 23) | (m << 13))
}

pub fn load_f32_buf_replicated(
    idx: Option<&mut SafetensorsIndex>,
    name: &str,
    comm: &mut Tp2Comm,
) -> Result<CudaBuf> {
    let world = comm.world_size();
    if world > 1 && comm.rank != 0 {
        let bytes = comm.recv_bytes()?;
        return buf_from_slice(&bytes);
    }
    let idx = idx.ok_or_else(|| anyhow!("rank 0 missing safetensors index"))?;
    let (meta, raw) = idx.get_tensor(name)?;
    let bytes = match meta.dtype.as_str() {
        "F32" => raw.to_vec(),
        "F16" => {
            let mut out = Vec::with_capacity(raw.len() * 2);
            for ch in raw.chunks_exact(2) {
                let v = f16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }
        "BF16" => {
            let mut out = Vec::with_capacity(raw.len() * 2);
            for ch in raw.chunks_exact(2) {
                let v = f32::from_bits((u16::from_le_bytes([ch[0], ch[1]]) as u32) << 16);
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }
        _ => raw.to_vec(),
    };
    if world > 1 {
        comm.send_bytes(&bytes)?;
    }
    buf_from_slice(&bytes)
}

fn f32_to_f16(v: f32) -> u16 {
    let b = v.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let m = b & 0x7fffff;
    if e <= 0 {
        if e < -10 {
            return s;
        }
        let mant = (m | 0x800000) >> (14 - e);
        return s | ((mant + 1) >> 1) as u16;
    }
    if e >= 31 {
        return s | 0x7c00;
    }
    let rounded = ((e as u32) << 10) | (m >> 13);
    let rem = m & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (rounded & 1) != 0) {
        s | (rounded + 1) as u16
    } else {
        s | rounded as u16
    }
}

fn convert_bytes_to_f16(dtype: &str, raw: &[u8]) -> Vec<u8> {
    match dtype {
        "F16" => raw.to_vec(),
        "BF16" => {
            let mut out = Vec::with_capacity(raw.len());
            for ch in raw.chunks_exact(2) {
                let v = f32::from_bits((u16::from_le_bytes([ch[0], ch[1]]) as u32) << 16);
                out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
            }
            out
        }
        "F32" => {
            let mut out = Vec::with_capacity(raw.len() / 2);
            for ch in raw.chunks_exact(4) {
                let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
            }
            out
        }
        _ => raw.to_vec(),
    }
}

pub fn load_f16_buf_replicated(
    idx: Option<&mut SafetensorsIndex>,
    name: &str,
    comm: &mut Tp2Comm,
) -> Result<CudaBuf> {
    let world = comm.world_size();
    if world > 1 && comm.rank != 0 {
        let bytes = comm.recv_bytes()?;
        return buf_from_slice(&bytes);
    }
    let idx = idx.ok_or_else(|| anyhow!("rank 0 missing safetensors index"))?;
    let (meta, raw) = idx.get_tensor(name)?;
    let bytes = convert_bytes_to_f16(&meta.dtype, raw);
    if world > 1 {
        comm.send_bytes(&bytes)?;
    }
    buf_from_slice(&bytes)
}

pub fn load_f16_buf_row_shard(
    idx: Option<&mut SafetensorsIndex>,
    name: &str,
    comm: &mut Tp2Comm,
) -> Result<CudaBuf> {
    let world = comm.world_size();
    if world <= 1 {
        return load_f16_buf_replicated(idx, name, comm);
    }
    if comm.rank != 0 {
        let bytes = comm.recv_bytes()?;
        return buf_from_slice(&bytes);
    }
    let idx = idx.ok_or_else(|| anyhow!("rank 0 missing safetensors index"))?;
    let (meta, raw) = idx.get_tensor(name)?;
    let bytes = convert_bytes_to_f16(&meta.dtype, raw);
    let half = bytes.len() / world;
    comm.send_bytes(&bytes[half..])?;
    buf_from_slice(&bytes[..half])
}

pub fn load_raw_buf_replicated(
    idx: Option<&mut SafetensorsIndex>,
    name: &str,
    comm: &mut Tp2Comm,
) -> Result<CudaBuf> {
    let world = comm.world_size();
    if world > 1 && comm.rank != 0 {
        let bytes = comm.recv_bytes()?;
        return buf_from_slice(&bytes);
    }
    let idx = idx.ok_or_else(|| anyhow!("rank 0 missing safetensors index"))?;
    let bytes = idx.get_tensor(name)?.1.to_vec();
    if world > 1 {
        comm.send_bytes(&bytes)?;
    }
    buf_from_slice(&bytes)
}

pub struct CompressorWeights {
    pub wkv: Exl3Linear,
    pub wgate: Option<Exl3Linear>,
    pub norm: CudaBuf,
    pub ratio: usize,
}

impl CompressorWeights {
    pub fn load(
        mut idx: Option<&mut SafetensorsIndex>,
        layer_id: usize,
        ratio: usize,
        comm: &mut Tp2Comm,
    ) -> Result<Self> {
        let p = format!("layers.{layer_id}.attn.compressor");
        let wkv = Exl3Linear::load_replicated(idx.as_deref_mut(), &format!("{p}.wkv"), comm)?;
        let wgate = if ratio > 1 {
            Some(Exl3Linear::load_replicated(idx.as_deref_mut(), &format!("{p}.wgate"), comm)?)
        } else {
            None
        };
        let norm = load_raw_buf_replicated(idx.as_deref_mut(), &format!("{p}.norm.weight"), comm)?;
        Ok(Self { wkv, wgate, norm, ratio })
    }
}

pub struct IndexerWeights {
    pub wk: Option<Exl3Linear>,
    pub k_norm: Option<CudaBuf>,
    pub wq_b: Exl3Linear,
    pub weights_proj: CudaBuf,
}

impl IndexerWeights {
    pub fn load(
        mut idx: Option<&mut SafetensorsIndex>,
        layer_id: usize,
        has_kv: bool,
        comm: &mut Tp2Comm,
    ) -> Result<Self> {
        let p = format!("layers.{layer_id}.attn.indexer");
        let wk = if has_kv {
            Some(Exl3Linear::load_replicated(idx.as_deref_mut(), &format!("{p}.wk"), comm)?)
        } else {
            None
        };
        let k_norm = if has_kv {
            Some(load_raw_buf_replicated(idx.as_deref_mut(), &format!("{p}.k_norm.weight"), comm)?)
        } else {
            None
        };
        let wq_b = Exl3Linear::load_replicated(idx.as_deref_mut(), &format!("{p}.wq_b"), comm)?;
        let weights_proj = load_f16_buf_replicated(idx.as_deref_mut(), &format!("{p}.weights_proj.weight"), comm)?;
        Ok(Self { wk, k_norm, wq_b, weights_proj })
    }
}

pub struct ExpertWeights {
    pub w1: Exl3Linear,
    pub w2: Exl3Linear,
    pub w3: Exl3Linear,
}

pub struct LayerWeights {
    pub attn_norm: CudaBuf,
    pub ffn_norm: CudaBuf,
    pub q_norm: CudaBuf,
    pub kv_norm: CudaBuf,
    pub attn_sink: CudaBuf,
    pub wq_a: Exl3Linear,
    pub wq_b: Exl3Linear,
    pub wkv: Exl3Linear,
    pub wo_a_slices: Vec<Exl3Linear>,
    pub d_wo_a_trel: CudaBuf,
    pub d_wo_a_suh: CudaBuf,
    pub d_wo_a_svh: CudaBuf,
    pub wo_b: Exl3Linear,
    pub gate_w: CudaBuf,
    pub gate_bias: CudaBuf,
    pub shared_w1: Exl3Linear,
    pub shared_w2: Exl3Linear,
    pub shared_w3: Exl3Linear,
    pub hc_attn_fn: CudaBuf,
    pub hc_attn_base: CudaBuf,
    pub hc_attn_scale: CudaBuf,
    pub hc_ffn_fn: CudaBuf,
    pub hc_ffn_base: CudaBuf,
    pub hc_ffn_scale: CudaBuf,
    pub experts: Vec<ExpertWeights>,
    pub expert_start: usize,
    pub d_w1_trel: CudaBuf,
    pub d_w1_suh: CudaBuf,
    pub d_w1_svh: CudaBuf,
    pub d_w2_trel: CudaBuf,
    pub d_w2_suh: CudaBuf,
    pub d_w2_svh: CudaBuf,
    pub d_w3_trel: CudaBuf,
    pub d_w3_suh: CudaBuf,
    pub d_w3_svh: CudaBuf,
}

fn upload_ptr_table(ptrs: &[u64]) -> Result<CudaBuf> {
    let bytes = unsafe { std::slice::from_raw_parts(ptrs.as_ptr() as *const u8, ptrs.len() * 8) };
    buf_from_slice(bytes)
}

impl LayerWeights {
    pub fn load(
        idx: Option<&mut SafetensorsIndex>,
        cfg: &DeepseekV41Config,
        layer_idx: usize,
        comm: &mut Tp2Comm,
    ) -> Result<Self> {
        Self::load_prefix(
            idx,
            cfg,
            &format!("layers.{layer_idx}"),
            cfg.text_config.n_routed_experts,
            comm,
        )
    }

    pub fn load_prefix(
        mut idx: Option<&mut SafetensorsIndex>,
        cfg: &DeepseekV41Config,
        p: &str,
        n_routed_experts: usize,
        comm: &mut Tp2Comm,
    ) -> Result<Self> {
        let tc = &cfg.text_config;
        let world = comm.world_size();

        let groups_per_rank = tc.o_groups / world;
        let mut wo_a_slices = Vec::with_capacity(groups_per_rank);
        for g_local in 0..groups_per_rank {
            wo_a_slices.push(Exl3Linear::load_wo_a_group(
                idx.as_deref_mut(),
                &format!("{p}.attn.wo_a"),
                g_local,
                g_local + groups_per_rank,
                tc.o_groups,
                comm,
            )?);
        }

        let expert_start = 0usize;
        let mut experts = Vec::with_capacity(n_routed_experts);
        for e in 0..n_routed_experts {
            experts.push(ExpertWeights {
                w1: Exl3Linear::load_col_shard(
                    idx.as_deref_mut(),
                    &format!("{p}.ffn.experts.{e}.w1"),
                    comm,
                )?,
                w2: Exl3Linear::load_row_shard(
                    idx.as_deref_mut(),
                    &format!("{p}.ffn.experts.{e}.w2"),
                    comm,
                )?,
                w3: Exl3Linear::load_col_shard(
                    idx.as_deref_mut(),
                    &format!("{p}.ffn.experts.{e}.w3"),
                    comm,
                )?,
            });
        }

        let d_wo_a_trel = upload_ptr_table(&wo_a_slices.iter().map(|s| s.trellis.ptr as u64).collect::<Vec<_>>())?;
        let d_wo_a_suh = upload_ptr_table(&wo_a_slices.iter().map(|s| s.suh.ptr as u64).collect::<Vec<_>>())?;
        let d_wo_a_svh = upload_ptr_table(&wo_a_slices.iter().map(|s| s.svh.ptr as u64).collect::<Vec<_>>())?;
        let d_w1_trel = upload_ptr_table(&experts.iter().map(|e| e.w1.trellis.ptr as u64).collect::<Vec<_>>())?;
        let d_w1_suh = upload_ptr_table(&experts.iter().map(|e| e.w1.suh.ptr as u64).collect::<Vec<_>>())?;
        let d_w1_svh = upload_ptr_table(&experts.iter().map(|e| e.w1.svh.ptr as u64).collect::<Vec<_>>())?;
        let d_w2_trel = upload_ptr_table(&experts.iter().map(|e| e.w2.trellis.ptr as u64).collect::<Vec<_>>())?;
        let d_w2_suh = upload_ptr_table(&experts.iter().map(|e| e.w2.suh.ptr as u64).collect::<Vec<_>>())?;
        let d_w2_svh = upload_ptr_table(&experts.iter().map(|e| e.w2.svh.ptr as u64).collect::<Vec<_>>())?;
        let d_w3_trel = upload_ptr_table(&experts.iter().map(|e| e.w3.trellis.ptr as u64).collect::<Vec<_>>())?;
        let d_w3_suh = upload_ptr_table(&experts.iter().map(|e| e.w3.suh.ptr as u64).collect::<Vec<_>>())?;
        let d_w3_svh = upload_ptr_table(&experts.iter().map(|e| e.w3.svh.ptr as u64).collect::<Vec<_>>())?;

        Ok(Self {
            attn_norm: load_raw_buf_replicated(idx.as_deref_mut(), &format!("{p}.attn_norm.weight"), comm)?,
            ffn_norm: load_raw_buf_replicated(idx.as_deref_mut(), &format!("{p}.ffn_norm.weight"), comm)?,
            q_norm: load_raw_buf_replicated(idx.as_deref_mut(), &format!("{p}.attn.q_norm.weight"), comm)?,
            kv_norm: load_raw_buf_replicated(idx.as_deref_mut(), &format!("{p}.attn.kv_norm.weight"), comm)?,
            attn_sink: load_raw_buf_replicated(idx.as_deref_mut(), &format!("{p}.attn.attn_sink"), comm)?,
            wq_a: Exl3Linear::load_replicated(idx.as_deref_mut(), &format!("{p}.attn.wq_a"), comm)?,
            wq_b: Exl3Linear::load_col_shard(idx.as_deref_mut(), &format!("{p}.attn.wq_b"), comm)?,
            wkv: Exl3Linear::load_replicated(idx.as_deref_mut(), &format!("{p}.attn.wkv"), comm)?,
            wo_a_slices,
            d_wo_a_trel,
            d_wo_a_suh,
            d_wo_a_svh,
            wo_b: Exl3Linear::load_row_shard(idx.as_deref_mut(), &format!("{p}.attn.wo_b"), comm)?,
            gate_w: load_f16_buf_replicated(idx.as_deref_mut(), &format!("{p}.ffn.gate.weight"), comm)?,
            gate_bias: load_f32_buf_replicated(idx.as_deref_mut(), &format!("{p}.ffn.gate.bias"), comm)?,
            shared_w1: Exl3Linear::load_col_shard(idx.as_deref_mut(), &format!("{p}.ffn.shared_experts.w1"), comm)?,
            shared_w2: Exl3Linear::load_row_shard(idx.as_deref_mut(), &format!("{p}.ffn.shared_experts.w2"), comm)?,
            shared_w3: Exl3Linear::load_col_shard(idx.as_deref_mut(), &format!("{p}.ffn.shared_experts.w3"), comm)?,
            hc_attn_fn: load_raw_buf_replicated(idx.as_deref_mut(), &format!("{p}.hc_attn_fn"), comm)?,
            hc_attn_base: load_raw_buf_replicated(idx.as_deref_mut(), &format!("{p}.hc_attn_base"), comm)?,
            hc_attn_scale: load_raw_buf_replicated(idx.as_deref_mut(), &format!("{p}.hc_attn_scale"), comm)?,
            hc_ffn_fn: load_raw_buf_replicated(idx.as_deref_mut(), &format!("{p}.hc_ffn_fn"), comm)?,
            hc_ffn_base: load_raw_buf_replicated(idx.as_deref_mut(), &format!("{p}.hc_ffn_base"), comm)?,
            hc_ffn_scale: load_raw_buf_replicated(idx.as_deref_mut(), &format!("{p}.hc_ffn_scale"), comm)?,
            experts,
            expert_start,
            d_w1_trel,
            d_w1_suh,
            d_w1_svh,
            d_w2_trel,
            d_w2_suh,
            d_w2_svh,
            d_w3_trel,
            d_w3_suh,
            d_w3_svh,
        })
    }
}
