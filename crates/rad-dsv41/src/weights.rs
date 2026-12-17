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

    #[allow(dead_code)]
    #[inline]
    pub fn is_fp4(&self) -> bool {
        self.bits == 1
    }

    #[inline]
    pub fn is_f16(&self) -> bool {
        self.bits == 16
    }

    #[inline]
    pub fn suh_or_null(&self) -> *const core::ffi::c_void {
        if self.bits < 2 || self.bits == 16 {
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

fn tile_fp8_n32k128(src: &[u8], k: usize, n: usize) -> Vec<u8> {
    if (k & 127) != 0 || (n & 31) != 0 {
        return src.to_vec();
    }
    let n_blks = n / 32;
    let k_stages = k / 128;
    let mut dst = vec![0u8; n * k];
    for nb in 0..n_blks {
        for ks in 0..k_stages {
            let tile_base = (nb * k_stages + ks) * 4096;
            let k_base = ks * 128;
            for r in 0..32 {
                let s_off = (nb * 32 + r) * k + k_base;
                let d_off = tile_base + r * 128;
                dst[d_off..d_off + 128].copy_from_slice(&src[s_off..s_off + 128]);
            }
        }
    }
    dst
}

pub fn tile_exl3_nbk8_into(src: &[u8], dst: &mut Vec<u8>, k: usize, n: usize, bits: usize) {
    if bits < 2 || (k & 15) != 0 || (n & 127) != 0 {
        dst.extend_from_slice(src);
        return;
    }
    let k_tiles = k / 16;
    let n_blks = n / 128;
    let block_bytes = 8 * exl3_halves(bits) * 16;
    if src.len() != k_tiles * n_blks * block_bytes {
        dst.extend_from_slice(src);
        return;
    }
    let base = dst.len();
    dst.resize(base + src.len(), 0);
    let out = &mut dst[base..base + src.len()];
    for nb in 0..n_blks {
        let d_nb = nb * k_tiles;
        for kt in 0..k_tiles {
            let s_off = (kt * n_blks + nb) * block_bytes;
            let d_off = (d_nb + kt) * block_bytes;
            out[d_off..d_off + block_bytes].copy_from_slice(&src[s_off..s_off + block_bytes]);
        }
    }
}

pub fn tile_exl3_nbk8(src: &[u8], k: usize, n: usize, bits: usize) -> Vec<u8> {
    let mut dst = Vec::with_capacity(src.len());
    tile_exl3_nbk8_into(src, &mut dst, k, n, bits);
    dst
}

impl Exl3Linear {
    fn from_parts(trel: &[u8], suh: &[u8], svh: &[u8], k: usize, n: usize, bits: usize) -> Result<Self> {
        let trellis = if bits == 0 && (k & 127) == 0 && (n & 31) == 0 {
            let tiled = tile_fp8_n32k128(trel, k, n);
            buf_from_slice(&tiled)?
        } else if bits >= 2 && bits != 16 && (k & 15) == 0 && (n & 127) == 0 {
            let tiled = tile_exl3_nbk8(trel, k, n, bits);
            buf_from_slice(&tiled)?
        } else {
            buf_from_slice(trel)?
        };
        Ok(Self {
            trellis,
            suh: buf_from_slice(suh)?,
            svh: buf_from_slice(svh)?,
            k,
            n,
            bits,
        })
    }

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
        Self::from_parts(&trel, &suh, &svh, k, n, bits)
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
            return Self::from_parts(&w, &sc, &dummy, k, n, bits);
        }
        if idx.is_dense_f16_linear(prefix) {
            let (wm, wb) = idx.get_tensor(&format!("{prefix}.weight"))?;
            let (n, k) = (wm.shape[0], wm.shape[1]);
            let w = convert_bytes_to_f16(&wm.dtype, wb);
            let dummy = [0u8; 16];
            if world > 1 {
                Self::send_raw(comm, &w, &dummy, &dummy, k, n, 16)?;
            }
            return Self::from_parts(&w, &dummy, &dummy, k, n, 16);
        }
        let (k, n, bits) = idx.exl3_shape_and_bits(prefix)?;
        let trel = idx.get_tensor(&format!("{prefix}.trellis"))?.1.to_vec();
        let suh = idx.get_tensor(&format!("{prefix}.suh"))?.1.to_vec();
        let svh = idx.get_tensor(&format!("{prefix}.svh"))?.1.to_vec();
        if world > 1 {
            Self::send_raw(comm, &trel, &suh, &svh, k, n, bits)?;
        }
        Self::from_parts(&trel, &suh, &svh, k, n, bits)
    }

    pub fn load_replicated_fp8_quantized(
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
            return Self::from_parts(&w, &sc, &dummy, k, n, bits);
        }
        if idx.is_dense_f16_linear(prefix) {
            let (wm, wb) = idx.get_tensor(&format!("{prefix}.weight"))?;
            let (n, k) = (wm.shape[0], wm.shape[1]);
            let w_f16 = convert_bytes_to_f16(&wm.dtype, wb);
            if (k & 127) == 0 && (n & 31) == 0 {
                let (w_fp8, sc_e8m0) = quantize_f16_to_fp8_ue8m0(&w_f16, k, n);
                let dummy = [0u8; 16];
                if world > 1 {
                    Self::send_raw(comm, &w_fp8, &sc_e8m0, &dummy, k, n, 0)?;
                }
                return Self::from_parts(&w_fp8, &sc_e8m0, &dummy, k, n, 0);
            }
            let dummy = [0u8; 16];
            if world > 1 {
                Self::send_raw(comm, &w_f16, &dummy, &dummy, k, n, 16)?;
            }
            return Self::from_parts(&w_f16, &dummy, &dummy, k, n, 16);
        }
        Self::load_replicated(Some(idx), prefix, comm)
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
            return Self::from_parts(&w0, &s0, &dummy, k, nl, bits);
        }
        if idx.is_dense_f16_linear(prefix) {
            let (wm, wb) = idx.get_tensor(&format!("{prefix}.weight"))?;
            let (n, k) = (wm.shape[0], wm.shape[1]);
            let w_all = convert_bytes_to_f16(&wm.dtype, wb);
            let nl = n / world;
            let half = nl * k * 2;
            let dummy = [0u8; 16];
            Self::send_raw(comm, &w_all[half..half * 2], &dummy, &dummy, k, nl, 16)?;
            return Self::from_parts(&w_all[..half], &dummy, &dummy, k, nl, 16);
        }
        let (k, n, bits) = idx.exl3_shape_and_bits(prefix)?;
        let trel_all = idx.get_tensor(&format!("{prefix}.trellis"))?.1.to_vec();
        let suh_all = idx.get_tensor(&format!("{prefix}.suh"))?.1.to_vec();
        let svh_all = idx.get_tensor(&format!("{prefix}.svh"))?.1.to_vec();
        let (t0, su0, sv0, nl) = slice_col_shard(&trel_all, &suh_all, &svh_all, k, n, bits, 0, world)?;
        let (t1, su1, sv1, _) = slice_col_shard(&trel_all, &suh_all, &svh_all, k, n, bits, 1, world)?;
        Self::send_raw(comm, &t1, &su1, &sv1, k, nl, bits)?;
        Self::from_parts(&t0, &su0, &sv0, k, nl, bits)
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
            return Self::from_parts(&w0, &s0, &dummy, kl, n, bits);
        }
        if idx.is_dense_f16_linear(prefix) {
            let (wm, wb) = idx.get_tensor(&format!("{prefix}.weight"))?;
            let (n, k) = (wm.shape[0], wm.shape[1]);
            let w_all = convert_bytes_to_f16(&wm.dtype, wb);
            let kl = k / world;
            let row_bytes = k * 2;
            let half_row = kl * 2;
            let mut w0 = Vec::with_capacity(n * half_row);
            let mut w1 = Vec::with_capacity(n * half_row);
            for r in 0..n {
                let b = r * row_bytes;
                w0.extend_from_slice(&w_all[b..b + half_row]);
                w1.extend_from_slice(&w_all[b + half_row..b + row_bytes]);
            }
            let dummy = [0u8; 16];
            Self::send_raw(comm, &w1, &dummy, &dummy, kl, n, 16)?;
            return Self::from_parts(&w0, &dummy, &dummy, kl, n, 16);
        }
        let (k, n, bits) = idx.exl3_shape_and_bits(prefix)?;
        let trel_all = idx.get_tensor(&format!("{prefix}.trellis"))?.1.to_vec();
        let suh_all = idx.get_tensor(&format!("{prefix}.suh"))?.1.to_vec();
        let svh_all = idx.get_tensor(&format!("{prefix}.svh"))?.1.to_vec();
        let (t0, su0, sv0, kl) = slice_row_shard(&trel_all, &suh_all, &svh_all, k, n, bits, 0, world)?;
        let (t1, su1, sv1, _) = slice_row_shard(&trel_all, &suh_all, &svh_all, k, n, bits, 1, world)?;
        Self::send_raw(comm, &t1, &su1, &sv1, kl, n, bits)?;
        Self::from_parts(&t0, &su0, &sv0, kl, n, bits)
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
        Self::from_parts(w0, s0, &dummy, k, n_g, 0)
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
            return Self::from_parts(&w0, &s0, &dummy, k0, n0, b0);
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
        Self::from_parts(&t0, &su0, &sv0, k0, n0, b0)
    }
}

pub(crate) fn f16_to_f32(bits: u16) -> f32 {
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

pub fn load_f16_bytes_replicated_opt(
    idx: Option<&mut SafetensorsIndex>,
    name: &str,
    comm: &mut Tp2Comm,
) -> Result<Option<Vec<u8>>> {
    let world = comm.world_size();
    if world > 1 && comm.rank != 0 {
        let bytes = comm.recv_bytes()?;
        return Ok(if bytes.is_empty() { None } else { Some(bytes) });
    }
    let idx = idx.ok_or_else(|| anyhow!("rank 0 missing safetensors index"))?;
    let bytes = if idx.contains(name) {
        let (meta, raw) = idx.get_tensor(name)?;
        convert_bytes_to_f16(&meta.dtype, raw)
    } else {
        Vec::new()
    };
    if world > 1 {
        comm.send_bytes(&bytes)?;
    }
    Ok(if bytes.is_empty() { None } else { Some(bytes) })
}

pub fn load_raw_bytes_replicated(
    idx: Option<&mut SafetensorsIndex>,
    name: &str,
    comm: &mut Tp2Comm,
) -> Result<Vec<u8>> {
    let world = comm.world_size();
    if world > 1 && comm.rank != 0 {
        return Ok(comm.recv_bytes()?);
    }
    let idx = idx.ok_or_else(|| anyhow!("rank 0 missing safetensors index"))?;
    let (_meta, raw) = idx.get_tensor(name)?;
    let bytes = raw.to_vec();
    if world > 1 {
        comm.send_bytes(&bytes)?;
    }
    Ok(bytes)
}

pub fn load_f16_and_i8_row_shard(
    idx: Option<&mut SafetensorsIndex>,
    name: &str,
    cols: usize,
    comm: &mut Tp2Comm,
) -> Result<(CudaBuf, CudaBuf, CudaBuf)> {
    let f16_bytes = {
        let world = comm.world_size();
        if world > 1 && comm.rank != 0 {
            comm.recv_bytes()?
        } else {
            let idx = idx.ok_or_else(|| anyhow!("rank 0 missing safetensors index"))?;
            let (meta, raw) = idx.get_tensor(name)?;
            let bytes = convert_bytes_to_f16(&meta.dtype, raw);
            if world > 1 {
                let half = bytes.len() / world;
                comm.send_bytes(&bytes[half..])?;
                bytes[..half].to_vec()
            } else {
                bytes
            }
        }
    };
    let rows = (f16_bytes.len() / 2) / cols;
    let mut i8_bytes = vec![0u8; rows * cols];
    let mut sc_bytes = Vec::with_capacity(rows * 2);
    for r in 0..rows {
        let row_off = r * cols * 2;
        let mut amax = 0.0f32;
        for c in 0..cols {
            let off = row_off + c * 2;
            let v = f16_to_f32(u16::from_le_bytes([f16_bytes[off], f16_bytes[off + 1]])).abs();
            if v > amax {
                amax = v;
            }
        }
        let sc = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
        sc_bytes.extend_from_slice(&f32_to_f16(sc).to_le_bytes());
        let dst_off = r * cols;
        for c in 0..cols {
            let off = row_off + c * 2;
            let v = f16_to_f32(u16::from_le_bytes([f16_bytes[off], f16_bytes[off + 1]]));
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            i8_bytes[dst_off + c] = q as u8;
        }
    }
    Ok((buf_from_slice(&f16_bytes)?, buf_from_slice(&i8_bytes)?, buf_from_slice(&sc_bytes)?))
}

#[allow(dead_code)]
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

fn f32_to_bf16(v: f32) -> u16 {
    let b = v.to_bits();
    let lsb = (b >> 16) & 1;
    let rounded = b.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

fn convert_bytes_to_bf16(dtype: &str, raw: &[u8]) -> Vec<u8> {
    match dtype {
        "BF16" => raw.to_vec(),
        "F32" => {
            let mut out = Vec::with_capacity(raw.len() / 2);
            for ch in raw.chunks_exact(4) {
                let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            out
        }
        "F16" => {
            let mut out = Vec::with_capacity(raw.len());
            for ch in raw.chunks_exact(2) {
                let v = f16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
                out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            out
        }
        _ => raw.to_vec(),
    }
}

pub fn load_bf16_buf_replicated(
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
    let bytes = convert_bytes_to_bf16(&meta.dtype, raw);
    if world > 1 {
        comm.send_bytes(&bytes)?;
    }
    buf_from_slice(&bytes)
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

pub struct ExpertSlab {
    pub _trel: CudaBuf,
    pub _suh: CudaBuf,
    pub _svh: CudaBuf,
    pub d_trel: CudaBuf,
    pub d_suh: CudaBuf,
    pub d_svh: CudaBuf,
    pub n_dim: usize,
    pub bits: usize,
}

fn align256(v: &mut Vec<u8>) {
    let rem = v.len() & 255;
    if rem != 0 {
        v.resize(v.len() + (256 - rem), 0);
    }
}

fn ptr_table_from_offs(base: *const core::ffi::c_void, offs: &[u64]) -> Result<CudaBuf> {
    let b = base as u64;
    let ptrs: Vec<u64> = offs.iter().map(|&o| b + o).collect();
    upload_ptr_table(&ptrs)
}

fn load_expert_proj_slab(
    idx: Option<&mut SafetensorsIndex>,
    p: &str,
    proj: &str,
    n_experts: usize,
    row_shard: bool,
    comm: &mut Tp2Comm,
) -> Result<ExpertSlab> {
    let world = comm.world_size();
    if world > 1 && comm.rank != 0 {
        let meta = comm.recv_u64_slice()?;
        let (n_dim, bits, n_e) = (meta[0] as usize, meta[1] as usize, meta[2] as usize);
        let offs = comm.recv_u64_slice()?;
        let trel_b = comm.recv_bytes()?;
        let suh_b = comm.recv_bytes()?;
        let svh_b = comm.recv_bytes()?;
        let trel = buf_from_slice(&trel_b)?;
        let suh = buf_from_slice(&suh_b)?;
        let svh = buf_from_slice(&svh_b)?;
        let d_trel = ptr_table_from_offs(trel.ptr, &offs[0..n_e])?;
        let d_suh = ptr_table_from_offs(suh.ptr, &offs[n_e..2 * n_e])?;
        let d_svh = ptr_table_from_offs(svh.ptr, &offs[2 * n_e..3 * n_e])?;
        return Ok(ExpertSlab { _trel: trel, _suh: suh, _svh: svh, d_trel, d_suh, d_svh, n_dim, bits });
    }
    let idx = idx.ok_or_else(|| anyhow!("rank 0 missing safetensors index"))?;
    let mut r0_t = Vec::new();
    let mut r0_su = Vec::new();
    let mut r0_sv = Vec::new();
    let mut r0_to = Vec::with_capacity(n_experts);
    let mut r0_suo = Vec::with_capacity(n_experts);
    let mut r0_svo = Vec::with_capacity(n_experts);
    let mut r1_t = Vec::new();
    let mut r1_su = Vec::new();
    let mut r1_sv = Vec::new();
    let mut r1_to = Vec::with_capacity(if world > 1 { n_experts } else { 0 });
    let mut r1_suo = Vec::with_capacity(if world > 1 { n_experts } else { 0 });
    let mut r1_svo = Vec::with_capacity(if world > 1 { n_experts } else { 0 });
    let mut n_dim = 0usize;
    let mut bits_out = 0usize;
    let dummy = [0u8; 16];
    for e in 0..n_experts {
        let prefix = format!("{p}.ffn.experts.{e}.{proj}");
        if let Some((w_all, sc_all, k, n, bits)) = read_fp8_or_fp4(idx, &prefix)? {
            bits_out = bits;
            if world <= 1 {
                n_dim = n;
                r0_to.push(r0_t.len() as u64); r0_t.extend_from_slice(&w_all); align256(&mut r0_t);
                r0_suo.push(r0_su.len() as u64); r0_su.extend_from_slice(&sc_all); align256(&mut r0_su);
                r0_svo.push(r0_sv.len() as u64); r0_sv.extend_from_slice(&dummy); align256(&mut r0_sv);
            } else if row_shard {
                n_dim = n;
                let (w0, s0, _) = if bits == 0 { slice_fp8_row_shard(&w_all, &sc_all, k, n, 0, world)? } else { slice_fp4_row_shard(&w_all, &sc_all, k, n, 0, world)? };
                let (w1, s1, _) = if bits == 0 { slice_fp8_row_shard(&w_all, &sc_all, k, n, 1, world)? } else { slice_fp4_row_shard(&w_all, &sc_all, k, n, 1, world)? };
                r0_to.push(r0_t.len() as u64); r0_t.extend_from_slice(&w0); align256(&mut r0_t);
                r0_suo.push(r0_su.len() as u64); r0_su.extend_from_slice(&s0); align256(&mut r0_su);
                r0_svo.push(r0_sv.len() as u64); r0_sv.extend_from_slice(&dummy); align256(&mut r0_sv);
                r1_to.push(r1_t.len() as u64); r1_t.extend_from_slice(&w1); align256(&mut r1_t);
                r1_suo.push(r1_su.len() as u64); r1_su.extend_from_slice(&s1); align256(&mut r1_su);
                r1_svo.push(r1_sv.len() as u64); r1_sv.extend_from_slice(&dummy); align256(&mut r1_sv);
            } else {
                let (w0, s0, nl) = if bits == 0 { slice_fp8_col_shard(&w_all, &sc_all, k, n, 0, world)? } else { slice_fp4_col_shard(&w_all, &sc_all, k, n, 0, world)? };
                let (w1, s1, _) = if bits == 0 { slice_fp8_col_shard(&w_all, &sc_all, k, n, 1, world)? } else { slice_fp4_col_shard(&w_all, &sc_all, k, n, 1, world)? };
                n_dim = nl;
                r0_to.push(r0_t.len() as u64); r0_t.extend_from_slice(&w0); align256(&mut r0_t);
                r0_suo.push(r0_su.len() as u64); r0_su.extend_from_slice(&s0); align256(&mut r0_su);
                r0_svo.push(r0_sv.len() as u64); r0_sv.extend_from_slice(&dummy); align256(&mut r0_sv);
                r1_to.push(r1_t.len() as u64); r1_t.extend_from_slice(&w1); align256(&mut r1_t);
                r1_suo.push(r1_su.len() as u64); r1_su.extend_from_slice(&s1); align256(&mut r1_su);
                r1_svo.push(r1_sv.len() as u64); r1_sv.extend_from_slice(&dummy); align256(&mut r1_sv);
            }
        } else {
            let (k, n, bits) = idx.exl3_shape_and_bits(&prefix)?;
            bits_out = bits;
            let trel_all = idx.get_tensor(&format!("{prefix}.trellis"))?.1.to_vec();
            let suh_all = idx.get_tensor(&format!("{prefix}.suh"))?.1.to_vec();
            let svh_all = idx.get_tensor(&format!("{prefix}.svh"))?.1.to_vec();
            if world <= 1 {
                n_dim = n;
                if e == 0 {
                    r0_t.reserve(n_experts * (trel_all.len() + 256));
                }
                r0_to.push(r0_t.len() as u64); tile_exl3_nbk8_into(&trel_all, &mut r0_t, k, n, bits); align256(&mut r0_t);
                r0_suo.push(r0_su.len() as u64); r0_su.extend_from_slice(&suh_all); align256(&mut r0_su);
                r0_svo.push(r0_sv.len() as u64); r0_sv.extend_from_slice(&svh_all); align256(&mut r0_sv);
            } else if row_shard {
                n_dim = n;
                let (t0, su0, sv0, kl) = slice_row_shard(&trel_all, &suh_all, &svh_all, k, n, bits, 0, world)?;
                let (t1, su1, sv1, _) = slice_row_shard(&trel_all, &suh_all, &svh_all, k, n, bits, 1, world)?;
                if e == 0 {
                    r0_t.reserve(n_experts * (t0.len() + 256));
                    r1_t.reserve(n_experts * (t1.len() + 256));
                }
                r0_to.push(r0_t.len() as u64); tile_exl3_nbk8_into(&t0, &mut r0_t, kl, n, bits); align256(&mut r0_t);
                r0_suo.push(r0_su.len() as u64); r0_su.extend_from_slice(&su0); align256(&mut r0_su);
                r0_svo.push(r0_sv.len() as u64); r0_sv.extend_from_slice(&sv0); align256(&mut r0_sv);
                r1_to.push(r1_t.len() as u64); tile_exl3_nbk8_into(&t1, &mut r1_t, kl, n, bits); align256(&mut r1_t);
                r1_suo.push(r1_su.len() as u64); r1_su.extend_from_slice(&su1); align256(&mut r1_su);
                r1_svo.push(r1_sv.len() as u64); r1_sv.extend_from_slice(&sv1); align256(&mut r1_sv);
            } else {
                let (t0, su0, sv0, nl) = slice_col_shard(&trel_all, &suh_all, &svh_all, k, n, bits, 0, world)?;
                let (t1, su1, sv1, _) = slice_col_shard(&trel_all, &suh_all, &svh_all, k, n, bits, 1, world)?;
                n_dim = nl;
                if e == 0 {
                    r0_t.reserve(n_experts * (t0.len() + 256));
                    r1_t.reserve(n_experts * (t1.len() + 256));
                }
                r0_to.push(r0_t.len() as u64); tile_exl3_nbk8_into(&t0, &mut r0_t, k, nl, bits); align256(&mut r0_t);
                r0_suo.push(r0_su.len() as u64); r0_su.extend_from_slice(&su0); align256(&mut r0_su);
                r0_svo.push(r0_sv.len() as u64); r0_sv.extend_from_slice(&sv0); align256(&mut r0_sv);
                r1_to.push(r1_t.len() as u64); tile_exl3_nbk8_into(&t1, &mut r1_t, k, nl, bits); align256(&mut r1_t);
                r1_suo.push(r1_su.len() as u64); r1_su.extend_from_slice(&su1); align256(&mut r1_su);
                r1_svo.push(r1_sv.len() as u64); r1_sv.extend_from_slice(&sv1); align256(&mut r1_sv);
            }
        }
    }
    if world > 1 {
        comm.send_u64_slice(&[n_dim as u64, bits_out as u64, n_experts as u64])?;
        let mut all_offs = Vec::with_capacity(3 * n_experts);
        all_offs.extend_from_slice(&r1_to);
        all_offs.extend_from_slice(&r1_suo);
        all_offs.extend_from_slice(&r1_svo);
        comm.send_u64_slice(&all_offs)?;
        comm.send_bytes(&r1_t)?;
        drop(r1_t);
        comm.send_bytes(&r1_su)?;
        drop(r1_su);
        comm.send_bytes(&r1_sv)?;
        drop(r1_sv);
    }
    let trel = buf_from_slice(&r0_t)?;
    drop(r0_t);
    let suh = buf_from_slice(&r0_su)?;
    drop(r0_su);
    let svh = buf_from_slice(&r0_sv)?;
    drop(r0_sv);
    let d_trel = ptr_table_from_offs(trel.ptr, &r0_to)?;
    let d_suh = ptr_table_from_offs(suh.ptr, &r0_suo)?;
    let d_svh = ptr_table_from_offs(svh.ptr, &r0_svo)?;
    Ok(ExpertSlab { _trel: trel, _suh: suh, _svh: svh, d_trel, d_suh, d_svh, n_dim, bits: bits_out })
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
    pub w1_slab: ExpertSlab,
    pub w2_slab: ExpertSlab,
    pub w3_slab: ExpertSlab,
    pub n_local_experts: usize,
    pub expert_start: usize,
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
        let w1_slab = load_expert_proj_slab(idx.as_deref_mut(), p, "w1", n_routed_experts, false, comm)?;
        let w2_slab = load_expert_proj_slab(idx.as_deref_mut(), p, "w2", n_routed_experts, true, comm)?;
        let w3_slab = load_expert_proj_slab(idx.as_deref_mut(), p, "w3", n_routed_experts, false, comm)?;

        let d_wo_a_trel = upload_ptr_table(&wo_a_slices.iter().map(|s| s.trellis.ptr as u64).collect::<Vec<_>>())?;
        let d_wo_a_suh = upload_ptr_table(&wo_a_slices.iter().map(|s| s.suh.ptr as u64).collect::<Vec<_>>())?;
        let d_wo_a_svh = upload_ptr_table(&wo_a_slices.iter().map(|s| s.svh.ptr as u64).collect::<Vec<_>>())?;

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
            hc_attn_fn: load_bf16_buf_replicated(idx.as_deref_mut(), &format!("{p}.hc_attn_fn"), comm)?,
            hc_attn_base: load_raw_buf_replicated(idx.as_deref_mut(), &format!("{p}.hc_attn_base"), comm)?,
            hc_attn_scale: load_raw_buf_replicated(idx.as_deref_mut(), &format!("{p}.hc_attn_scale"), comm)?,
            hc_ffn_fn: load_bf16_buf_replicated(idx.as_deref_mut(), &format!("{p}.hc_ffn_fn"), comm)?,
            hc_ffn_base: load_raw_buf_replicated(idx.as_deref_mut(), &format!("{p}.hc_ffn_base"), comm)?,
            hc_ffn_scale: load_raw_buf_replicated(idx.as_deref_mut(), &format!("{p}.hc_ffn_scale"), comm)?,
            w1_slab,
            w2_slab,
            w3_slab,
            n_local_experts: n_routed_experts,
            expert_start,
        })
    }
}

#[inline]
fn f32_to_e4m3(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0u8 };
    let ax = x.abs().min(448.0f32);
    if ax < 0.015625f32 {
        let m = (ax * 512.0f32).round() as u8;
        if m >= 8 {
            return sign | 0x08u8;
        }
        return sign | m;
    }
    let fb = ax.to_bits();
    let mut exp = ((fb >> 23) & 0xff) as i32 - 120;
    let frac = fb & 0x7fffff;
    let mut man = ((frac + (1 << 19)) >> 20) as i32;
    if man >= 8 {
        man = 0;
        exp += 1;
    }
    if exp >= 15 && man >= 7 {
        exp = 15;
        man = 6;
    }
    sign | ((exp.clamp(1, 15) as u8) << 3) | (man as u8)
}

pub fn quantize_f16_to_fp8_ue8m0(w_f16: &[u8], k: usize, n: usize) -> (Vec<u8>, Vec<u8>) {
    let nb_r = n / 32;
    let nb_k = k / 32;
    let mut w_out = vec![0u8; n * k];
    let mut sc_out = vec![255u8; nb_r * nb_k];
    let n_threads = 16usize.min(nb_r).max(1);
    let rb_per_t = (nb_r + n_threads - 1) / n_threads;
    std::thread::scope(|s| {
        let mut w_rem = w_out.as_mut_slice();
        let mut s_rem = sc_out.as_mut_slice();
        for t in 0..n_threads {
            let rb0 = t * rb_per_t;
            if rb0 >= nb_r {
                break;
            }
            let rb_cnt = (nb_r - rb0).min(rb_per_t);
            let (w_chunk, w_rest) = w_rem.split_at_mut(rb_cnt * 32 * k);
            let (s_chunk, s_rest) = s_rem.split_at_mut(rb_cnt * nb_k);
            w_rem = w_rest;
            s_rem = s_rest;
            s.spawn(move || {
                for lrb in 0..rb_cnt {
                    let grb = rb0 + lrb;
                    for kb in 0..nb_k {
                        let mut amax = 0.0f32;
                        for r in 0..32 {
                            let row = grb * 32 + r;
                            let base = (row * k + kb * 32) * 2;
                            for c in 0..32 {
                                let off = base + c * 2;
                                let v = f16_to_f32(u16::from_le_bytes([w_f16[off], w_f16[off + 1]])).abs();
                                if v > amax {
                                    amax = v;
                                }
                            }
                        }
                        if amax == 0.0 {
                            s_chunk[lrb * nb_k + kb] = 255u8;
                            continue;
                        }
                        let needed = amax / 448.0f32;
                        let nb = needed.to_bits();
                        let mut e = ((nb >> 23) & 0xff) as i32;
                        if (nb & 0x7fffff) != 0 {
                            e += 1;
                        }
                        let ec = e.clamp(1, 254) as u8;
                        let scale = f32::from_bits((ec as u32) << 23);
                        let inv = 1.0f32 / scale;
                        s_chunk[lrb * nb_k + kb] = ec;
                        for r in 0..32 {
                            let row = grb * 32 + r;
                            let src_base = (row * k + kb * 32) * 2;
                            let dst_base = (lrb * 32 + r) * k + kb * 32;
                            for c in 0..32 {
                                let off = src_base + c * 2;
                                let v = f16_to_f32(u16::from_le_bytes([w_f16[off], w_f16[off + 1]]));
                                w_chunk[dst_base + c] = f32_to_e4m3(v * inv);
                            }
                        }
                    }
                }
            });
        }
    });
    (w_out, sc_out)
}

#[cfg(test)]
mod fp8_quant_tests {
    use super::*;

    fn decode_e4m3(b: u8) -> f32 {
        let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = (b >> 3) & 0x0f;
        let man = b & 0x07;
        if exp == 15 && man == 7 {
            0.0f32
        } else if exp == 0 {
            sign * (man as f32 / 8.0f32) * 2.0f32.powi(-6)
        } else {
            sign * (1.0f32 + man as f32 / 8.0f32) * 2.0f32.powi(exp as i32 - 7)
        }
    }

    #[test]
    fn fp8_ue8m0_quant_roundtrip_high_cosine() {
        let k = 128usize;
        let n = 64usize;
        let mut raw = Vec::with_capacity(n * k * 2);
        let mut orig = Vec::with_capacity(n * k);
        let mut st = 0x1234_5678_9abc_def0u64;
        for _ in 0..(n * k) {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let f = (((st >> 40) as i32) as f32 / 16_777_216.0f32 - 0.5f32) * 0.4f32;
            let h = f32_to_f16(f);
            raw.extend_from_slice(&h.to_le_bytes());
            orig.push(f16_to_f32(h));
        }
        let (wq, sq) = quantize_f16_to_fp8_ue8m0(&raw, k, n);
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for r in 0..n {
            for c in 0..k {
                let sc_b = sq[(r / 32) * (k / 32) + (c / 32)];
                let sc = if sc_b == 255 { 0.0f32 } else { f32::from_bits((sc_b as u32) << 23) };
                let rec = decode_e4m3(wq[r * k + c]) * sc;
                let refv = orig[r * k + c];
                dot += (refv as f64) * (rec as f64);
                na += (refv as f64) * (refv as f64);
                nb += (rec as f64) * (rec as f64);
            }
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(cos > 0.999, "cos={cos}");
    }
}
