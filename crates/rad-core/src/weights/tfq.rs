use anyhow::{anyhow, Result};
use memmap2::Mmap;
use rad_hip::DevBuf;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use crate::weights::{
    convert_q8_host_to_gpu_q4, dequant, dev_alloc, dev_copy_from, q4_soa_row_bytes,
    upload_bytes, upload_f32, GpuLinear, LinearFormat,
};

const MAGIC_TFP6: u32 = 0x3650_4654;
const FORMAT_VER: u32 = 6;
const ALIGN_16K: usize = 16384;
const TFQ6_L: u32 = 18;
const TFQ6_MASK: u32 = 0x3FFFF;
const TFQ6_SEED: u32 = 0x9E37_5A5A;
const FLAG_HAS_SU: u32 = 1 << 0;
const FLAG_HAS_SV: u32 = 1 << 1;
const FLAG_PER_ROWBLK_RATE: u32 = 1 << 2;
const FLAG_A8_HADAMARD: u32 = 1 << 3;
const VALID_HDR_FLAGS: u32 = FLAG_A8_HADAMARD;
const VALID_META_FLAGS: u32 = FLAG_HAS_SU | FLAG_HAS_SV | FLAG_PER_ROWBLK_RATE | FLAG_A8_HADAMARD;
const NO_VEC: u32 = 0xFFFF_FFFF;

const TFQ6_M0: [u32; 4] = [0x6A09_E667, 0xBB67_AE85, 0x3C6E_F373, 0xA54F_F53B];
const TFQ6_M1: [u32; 4] = [0x510E_527F, 0x9B05_688D, 0x1F83_D9AB, 0x5BE0_CD19];

#[derive(Clone, Copy)]
struct Tfq6RateSpec {
    ks_c: u32,
    f_bits: u32,
    a_mul: u32,
    b_mul: u32,
    bias_byte: u32,
    w_c: u32,
    w_tot: u32,
    unit_u32: u32,
}

const TFQ6_RATES: [Tfq6RateSpec; 13] = [
    Tfq6RateSpec { ks_c: 0, f_bits: 0, a_mul: 0, b_mul: 0, bias_byte: 0, w_c: 0, w_tot: 0, unit_u32: 0 },
    Tfq6RateSpec { ks_c: 0, f_bits: 0, a_mul: 0, b_mul: 0, bias_byte: 0, w_c: 0, w_tot: 0, unit_u32: 0 },
    Tfq6RateSpec { ks_c: 0, f_bits: 0, a_mul: 0, b_mul: 0, bias_byte: 0, w_c: 0, w_tot: 0, unit_u32: 0 },
    Tfq6RateSpec { ks_c: 6, f_bits: 0, a_mul: 1, b_mul: 0, bias_byte: 98, w_c: 12, w_tot: 12, unit_u32: 0x3DD1_EB85 },
    Tfq6RateSpec { ks_c: 8, f_bits: 0, a_mul: 1, b_mul: 0, bias_byte: 98, w_c: 16, w_tot: 16, unit_u32: 0x3DE5_6042 },
    Tfq6RateSpec { ks_c: 6, f_bits: 1, a_mul: 1, b_mul: 6, bias_byte: 92, w_c: 12, w_tot: 20, unit_u32: 0x3DC7_AE14 },
    Tfq6RateSpec { ks_c: 8, f_bits: 1, a_mul: 1, b_mul: 5, bias_byte: 93, w_c: 16, w_tot: 24, unit_u32: 0x3DD9_1687 },
    Tfq6RateSpec { ks_c: 6, f_bits: 2, a_mul: 1, b_mul: 3, bias_byte: 89, w_c: 12, w_tot: 28, unit_u32: 0x3DCC_CCCD },
    Tfq6RateSpec { ks_c: 8, f_bits: 2, a_mul: 2, b_mul: 5, bias_byte: 53, w_c: 16, w_tot: 32, unit_u32: 0x3D54_FDF4 },
    Tfq6RateSpec { ks_c: 6, f_bits: 3, a_mul: 3, b_mul: 5, bias_byte: 3, w_c: 12, w_tot: 36, unit_u32: 0x3CFD_F3B6 },
    Tfq6RateSpec { ks_c: 8, f_bits: 3, a_mul: 3, b_mul: 5, bias_byte: 3, w_c: 16, w_tot: 40, unit_u32: 0x3CFD_F3B6 },
    Tfq6RateSpec { ks_c: 6, f_bits: 4, a_mul: 3, b_mul: 2, bias_byte: 8, w_c: 12, w_tot: 44, unit_u32: 0x3D13_74BC },
    Tfq6RateSpec { ks_c: 8, f_bits: 4, a_mul: 3, b_mul: 2, bias_byte: 8, w_c: 16, w_tot: 48, unit_u32: 0x3D16_BB99 },
];

#[inline]
fn read_le16(p: &[u8]) -> u16 {
    u16::from_le_bytes([p[0], p[1]])
}

#[inline]
fn read_le32(p: &[u8]) -> u32 {
    u32::from_le_bytes([p[0], p[1], p[2], p[3]])
}

#[inline]
fn read_le64(p: &[u8]) -> u64 {
    u64::from_le_bytes([p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]])
}

#[inline]
fn xxh64_round(acc: u64, inp: u64) -> u64 {
    const P1: u64 = 0x9E37_79B1_85EB_CA87;
    const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
    acc.wrapping_add(inp.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1)
}

#[inline]
fn xxh64_merge(mut acc: u64, val: u64) -> u64 {
    const P1: u64 = 0x9E37_79B1_85EB_CA87;
    const P4: u64 = 0x85EB_CA77_C2B2_AE63;
    acc ^= xxh64_round(0, val);
    acc.wrapping_mul(P1).wrapping_add(P4)
}

pub fn xxh64(data: &[u8], seed: u64) -> u64 {
    const P1: u64 = 0x9E37_79B1_85EB_CA87;
    const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
    const P3: u64 = 0x1656_67B1_9E37_79F9;
    const P4: u64 = 0x85EB_CA77_C2B2_AE63;
    const P5: u64 = 0x27D4_EB2F_1656_67C5;
    let len = data.len();
    let mut i = 0usize;
    let mut h: u64;
    if len >= 32 {
        let lim = len - 32;
        let mut v1 = seed.wrapping_add(P1).wrapping_add(P2);
        let mut v2 = seed.wrapping_add(P2);
        let mut v3 = seed;
        let mut v4 = seed.wrapping_sub(P1);
        while i <= lim {
            v1 = xxh64_round(v1, read_le64(&data[i..i + 8]));
            v2 = xxh64_round(v2, read_le64(&data[i + 8..i + 16]));
            v3 = xxh64_round(v3, read_le64(&data[i + 16..i + 24]));
            v4 = xxh64_round(v4, read_le64(&data[i + 24..i + 32]));
            i += 32;
        }
        h = v1.rotate_left(1)
            .wrapping_add(v2.rotate_left(7))
            .wrapping_add(v3.rotate_left(12))
            .wrapping_add(v4.rotate_left(18));
        h = xxh64_merge(h, v1);
        h = xxh64_merge(h, v2);
        h = xxh64_merge(h, v3);
        h = xxh64_merge(h, v4);
    } else {
        h = seed.wrapping_add(P5);
    }
    h = h.wrapping_add(len as u64);
    while i + 8 <= len {
        let k1 = xxh64_round(0, read_le64(&data[i..i + 8]));
        h ^= k1;
        h = h.rotate_left(27).wrapping_mul(P1).wrapping_add(P4);
        i += 8;
    }
    if i + 4 <= len {
        h ^= (read_le32(&data[i..i + 4]) as u64).wrapping_mul(P1);
        h = h.rotate_left(23).wrapping_mul(P2).wrapping_add(P3);
        i += 4;
    }
    while i < len {
        h ^= (data[i] as u64).wrapping_mul(P5);
        h = h.rotate_left(11).wrapping_mul(P1);
        i += 1;
    }
    h ^= h >> 33;
    h = h.wrapping_mul(P2);
    h ^= h >> 29;
    h = h.wrapping_mul(P3);
    h ^ (h >> 32)
}

#[inline]
fn ror18_7(x: u32) -> u32 {
    ((x >> 7) | (x << 11)) & TFQ6_MASK
}

pub fn decode_tile_i8(words: &[u32], rate_x2: u32, out_i8: &mut [i8; 256]) -> Result<()> {
    if !(3..=12).contains(&rate_x2) {
        anyhow::bail!("invalid tfp6 rate_x2={rate_x2}");
    }
    let rp = TFQ6_RATES[rate_x2 as usize];
    if words.len() < rp.w_tot as usize {
        anyhow::bail!("tfp6 tile words too short: {} < {}", words.len(), rp.w_tot);
    }
    let ks = rp.ks_c;
    let wc = rp.w_c as usize;
    let fb = rp.f_bits;
    let a_mul = rp.a_mul;
    let b2 = 2u32 * rp.b_mul;
    let bias_swar = rp.bias_byte.wrapping_mul(0x0101_0101);
    let b0_base = 32u32 - TFQ6_L + ks;
    let win_sh = 64u32 - (TFQ6_L + ks);
    let mut states = [0u32; 64];
    for l in 0..32u32 {
        let b0 = b0_base + (2u32 * ks) * l;
        let widx = (b0 >> 5) as usize;
        let off = b0 & 31u32;
        let t0w = if widx == 0 { TFQ6_SEED } else { words[widx - 1] };
        let t1w = if widx < wc { words[widx] } else { 0u32 };
        let pair = ((t0w as u64) << 32) | (t1w as u64);
        let win = ((pair << off) >> win_sh) as u32;
        states[(2 * l) as usize] = (win >> ks) & TFQ6_MASK;
        states[(2 * l + 1) as usize] = win & TFQ6_MASK;
    }
    for t in 0..64usize {
        let x = states[t];
        let a = x.wrapping_mul(TFQ6_M0[t & 3]);
        let b = ror18_7(x).wrapping_mul(TFQ6_M1[t & 3]);
        let s4 = (a & 0x0F0F_0F0F)
            .wrapping_add((a >> 4) & 0x0F0F_0F0F)
            .wrapping_add(b & 0x0F0F_0F0F)
            .wrapping_add((b >> 4) & 0x0F0F_0F0F);
        let mut u = s4.wrapping_mul(a_mul);
        if fb == 1 {
            let f = (words[wc + (t >> 3)] >> (t & 7)) & 0x0101_0101;
            u = u.wrapping_add(f.wrapping_mul(b2));
        } else if fb == 2 {
            let f = (words[wc + (t >> 2)] >> ((t & 3) * 2)) & 0x0303_0303;
            u = u.wrapping_add(f.wrapping_mul(b2));
        } else if fb == 3 {
            let wi = t >> 3;
            let sh = t & 7;
            let p0 = (words[wc + wi] >> sh) & 0x0101_0101;
            let p1 = (words[wc + wi + 8] >> sh) & 0x0101_0101;
            let p2 = (words[wc + wi + 16] >> sh) & 0x0101_0101;
            u = u.wrapping_add((p0 | (p1 << 1) | (p2 << 2)).wrapping_mul(b2));
        } else if fb == 4 {
            let f = (words[wc + (t >> 1)] >> ((t & 1) * 4)) & 0x0F0F_0F0F;
            u = u.wrapping_add(f.wrapping_mul(b2));
        }
        let pk = u.wrapping_add(bias_swar) ^ 0x8080_8080;
        let base = t * 4;
        out_i8[base] = (pk & 0xFF) as u8 as i8;
        out_i8[base + 1] = ((pk >> 8) & 0xFF) as u8 as i8;
        out_i8[base + 2] = ((pk >> 16) & 0xFF) as u8 as i8;
        out_i8[base + 3] = ((pk >> 24) & 0xFF) as u8 as i8;
    }
    Ok(())
}

#[inline]
fn fwht128_1d_i32(x: &mut [i32]) {
    let mut h = 1usize;
    while h < 128 {
        let mut i = 0usize;
        while i < 128 {
            for j in 0..h {
                let a = x[i + j];
                let b = x[i + j + h];
                x[i + j] = a + b;
                x[i + j + h] = a - b;
            }
            i += h * 2;
        }
        h <<= 1;
    }
}

fn fwht128_2d_i32(blk: &mut [i32; 128 * 128]) {
    for r in 0..128 {
        fwht128_1d_i32(&mut blk[r * 128..(r + 1) * 128]);
    }
    let mut col = [0i32; 128];
    for c in 0..128 {
        for r in 0..128 {
            col[r] = blk[r * 128 + c];
        }
        fwht128_1d_i32(&mut col);
        for r in 0..128 {
            blk[r * 128 + c] = col[r];
        }
    }
}

#[derive(Clone)]
pub struct Tfp6TensorMeta {
    pub name: String,
    pub r: usize,
    pub c: usize,
    pub orig_r: usize,
    pub orig_c: usize,
    pub rate_x2: u32,
    pub flags: u32,
    pub sc_off: usize,
    pub su_off: u32,
    pub sv_off: u32,
    pub word_off: usize,
    pub word_count: usize,
    pub weight_xxh64: u64,
    pub block_meta_off: usize,
}

pub struct Tfp6Shard {
    mmap: Mmap,
    pub hdr_flags: u32,
    pub off_scales: usize,
    pub off_su_sv: usize,
    pub off_weights: usize,
    pub tot_scales: usize,
    pub tot_words: usize,
    pub metas: Vec<Tfp6TensorMeta>,
    by_name: HashMap<String, usize>,
}

impl Tfp6Shard {
    pub fn open(path: &Path) -> Result<Self> {
        let f = File::open(path)?;
        let mmap = unsafe { Mmap::map(&f)? };
        if mmap.len() < 64 || (mmap.len() % ALIGN_16K) != 0 {
            anyhow::bail!("invalid tfp6 file size {} in {:?}", mmap.len(), path);
        }
        let magic = read_le32(&mmap[0..4]);
        let ver = read_le32(&mmap[4..8]);
        let num_tensors = read_le32(&mmap[8..12]) as usize;
        let hdr_flags = read_le32(&mmap[12..16]);
        let off_meta = read_le64(&mmap[16..24]) as usize;
        let off_scales = read_le64(&mmap[24..32]) as usize;
        let off_su_sv = read_le64(&mmap[32..40]) as usize;
        let off_weights = read_le64(&mmap[40..48]) as usize;
        let tot_scales = read_le64(&mmap[48..56]) as usize;
        let tot_words = read_le64(&mmap[56..64]) as usize;
        if magic != MAGIC_TFP6 || ver != FORMAT_VER {
            anyhow::bail!("bad tfp6 magic=0x{magic:08x} ver={ver} in {:?}", path);
        }
        if (hdr_flags & !VALID_HDR_FLAGS) != 0 {
            anyhow::bail!("unknown tfp6 hdr_flags=0x{hdr_flags:x}");
        }
        if off_scales % ALIGN_16K != 0 || off_su_sv % ALIGN_16K != 0 || off_weights % ALIGN_16K != 0 {
            anyhow::bail!("unaligned tfp6 sections in {:?}", path);
        }
        if off_meta + num_tensors * 128 > off_scales
            || off_scales + tot_scales * 2 > off_su_sv
            || off_su_sv > off_weights
            || off_weights + tot_words * 4 > mmap.len()
        {
            anyhow::bail!("tfp6 section bounds invalid in {:?}", path);
        }
        let mut metas = Vec::with_capacity(num_tensors);
        let mut by_name = HashMap::with_capacity(num_tensors);
        for i in 0..num_tensors {
            let p = &mmap[off_meta + i * 128..off_meta + (i + 1) * 128];
            let nul = p[..56].iter().position(|&b| b == 0).unwrap_or(56);
            if nul == 0 || nul == 56 {
                anyhow::bail!("invalid tfp6 tensor name at index {i}");
            }
            let name = String::from_utf8(p[..nul].to_vec())?;
            let r = read_le32(&p[56..60]) as usize;
            let c = read_le32(&p[60..64]) as usize;
            let orig_r = read_le32(&p[64..68]) as usize;
            let orig_c = read_le32(&p[68..72]) as usize;
            let rate_x2 = read_le32(&p[72..76]);
            let flags = read_le32(&p[76..80]);
            let sc_off = read_le32(&p[80..84]) as usize;
            let su_off = read_le32(&p[84..88]);
            let sv_off = read_le32(&p[88..92]);
            let word_off = read_le64(&p[96..104]) as usize;
            let word_count = read_le64(&p[104..112]) as usize;
            let weight_xxh64 = read_le64(&p[112..120]);
            let block_meta_off = read_le64(&p[120..128]) as usize;
            if (flags & !VALID_META_FLAGS) != 0 || r == 0 || c == 0 || (r & 127) != 0 || (c & 127) != 0 {
                anyhow::bail!("invalid tfp6 meta for {name}");
            }
            by_name.insert(name.clone(), i);
            metas.push(Tfp6TensorMeta {
                name,
                r,
                c,
                orig_r: if orig_r == 0 { r } else { orig_r },
                orig_c: if orig_c == 0 { c } else { orig_c },
                rate_x2,
                flags,
                sc_off,
                su_off,
                sv_off,
                word_off,
                word_count,
                weight_xxh64,
                block_meta_off,
            });
        }
        Ok(Self {
            mmap,
            hdr_flags,
            off_scales,
            off_su_sv,
            off_weights,
            tot_scales,
            tot_words,
            metas,
            by_name,
        })
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.by_name.contains_key(name)
    }

    pub fn meta(&self, name: &str) -> Option<&Tfp6TensorMeta> {
        self.by_name.get(name).map(|&i| &self.metas[i])
    }

    fn resolve_rowblk(&self, m: &Tfp6TensorMeta, verify_xxh: bool) -> Result<(Vec<u8>, Vec<usize>)> {
        let nbr = m.r / 128;
        let nbc = m.c / 128;
        if verify_xxh {
            let w_byte_off = self.off_weights + m.word_off * 4;
            let w_bytes = &self.mmap[w_byte_off..w_byte_off + m.word_count * 4];
            let got = xxh64(w_bytes, 0);
            if got != m.weight_xxh64 {
                anyhow::bail!(
                    "tfp6 xxh64 mismatch on {}: got 0x{:016x} expected 0x{:016x}",
                    m.name, got, m.weight_xxh64
                );
            }
        }
        let mut rb_rates = vec![0u8; nbr];
        let mut rb_offs = vec![0usize; nbr + 1];
        if (m.flags & FLAG_PER_ROWBLK_RATE) == 0 {
            if !(3..=12).contains(&m.rate_x2) {
                anyhow::bail!("invalid uniform rate_x2={} on {}", m.rate_x2, m.name);
            }
            let r = m.rate_x2 as usize;
            let mut cur = 0usize;
            for br in 0..nbr {
                rb_rates[br] = m.rate_x2 as u8;
                rb_offs[br] = cur;
                cur += nbc * 256 * r;
            }
            rb_offs[nbr] = cur;
        } else {
            let pad = (8 - (nbr & 7)) & 7;
            let bm = &self.mmap[m.block_meta_off..];
            let offs_pos = nbr + pad;
            let mut cur = 0usize;
            for br in 0..nbr {
                let r = bm[br];
                if !(3..=12).contains(&r) {
                    anyhow::bail!("invalid per-rowblk rate {} on {}", r, m.name);
                }
                rb_rates[br] = r;
                rb_offs[br] = cur;
                cur += nbc * 256 * (r as usize);
                let nxt = read_le64(&bm[offs_pos + (br + 1) * 8..offs_pos + (br + 2) * 8]) as usize;
                if nxt != cur {
                    anyhow::bail!("rowblk offset mismatch on {}", m.name);
                }
            }
            rb_offs[nbr] = cur;
        }
        Ok((rb_rates, rb_offs))
    }

    pub fn decode_f32(&self, name: &str, verify_xxh: bool) -> Result<Vec<f32>> {
        let m = self.meta(name).ok_or_else(|| anyhow!("missing tfp6 tensor {name}"))?;
        let (rb_rates, rb_offs) = self.resolve_rowblk(m, verify_xxh)?;
        let nbr = m.r / 128;
        let nbc = m.c / 128;
        let w_base = self.off_weights + m.word_off * 4;
        let mut w_full = vec![0.0f32; m.r * m.c];
        let mut tile_w = [0u32; 48];
        let mut tile_i8 = [0i8; 256];
        let mut blk_i32 = [0i32; 128 * 128];
        for br in 0..nbr {
            let r2 = rb_rates[br] as u32;
            let tw = (4 * r2) as usize;
            let unit = f32::from_bits(TFQ6_RATES[r2 as usize].unit_u32);
            let rb_base = rb_offs[br];
            for bc in 0..nbc {
                let sc_pos = self.off_scales + (m.sc_off + br * nbc + bc) * 2;
                let sc = dequant::f16_to_f32(read_le16(&self.mmap[sc_pos..sc_pos + 2]));
                let sc_u_inv = sc * unit * 0.0078125f32;
                let blk_base = rb_base + bc * 64 * tw;
                for tc8 in 0..8usize {
                    for tr8 in 0..8usize {
                        let t_base = blk_base + (8 * tc8 + tr8) * tw;
                        for wi in 0..tw {
                            let bo = w_base + (t_base + wi) * 4;
                            tile_w[wi] = read_le32(&self.mmap[bo..bo + 4]);
                        }
                        decode_tile_i8(&tile_w[..tw], r2, &mut tile_i8)?;
                        for rr in 0..16usize {
                            let dst_row = (tr8 * 16 + rr) * 128 + tc8 * 16;
                            let src_row = rr * 16;
                            for cc in 0..16usize {
                                blk_i32[dst_row + cc] = tile_i8[src_row + cc] as i32;
                            }
                        }
                    }
                }
                fwht128_2d_i32(&mut blk_i32);
                for rr in 0..128usize {
                    let dst_off = (br * 128 + rr) * m.c + bc * 128;
                    let src_off = rr * 128;
                    for cc in 0..128usize {
                        w_full[dst_off + cc] = (blk_i32[src_off + cc] as f32) * sc_u_inv;
                    }
                }
            }
        }
        if (m.flags & FLAG_HAS_SV) != 0 && m.sv_off != NO_VEC {
            let sv_base = self.off_su_sv + (m.sv_off as usize) * 2;
            for r in 0..m.r {
                let sv = dequant::f16_to_f32(read_le16(&self.mmap[sv_base + r * 2..sv_base + r * 2 + 2]));
                let row = &mut w_full[r * m.c..(r + 1) * m.c];
                for v in row {
                    *v *= sv;
                }
            }
        }
        if (m.flags & FLAG_HAS_SU) != 0 && m.su_off != NO_VEC {
            let su_base = self.off_su_sv + (m.su_off as usize) * 2;
            let mut su = vec![0.0f32; m.c];
            for c in 0..m.c {
                su[c] = dequant::f16_to_f32(read_le16(&self.mmap[su_base + c * 2..su_base + c * 2 + 2]));
            }
            for r in 0..m.r {
                let row = &mut w_full[r * m.c..(r + 1) * m.c];
                for c in 0..m.c {
                    row[c] *= su[c];
                }
            }
        }
        if m.orig_r == m.r && m.orig_c == m.c {
            return Ok(w_full);
        }
        let mut out = vec![0.0f32; m.orig_r * m.orig_c];
        for r in 0..m.orig_r {
            out[r * m.orig_c..(r + 1) * m.orig_c].copy_from_slice(&w_full[r * m.c..r * m.c + m.orig_c]);
        }
        Ok(out)
    }

    pub fn decode_q8_0(&self, name: &str, verify_xxh: bool) -> Result<(Vec<u8>, usize, usize)> {
        let m = self.meta(name).ok_or_else(|| anyhow!("missing tfp6 tensor {name}"))?;
        let vals = self.decode_f32(name, verify_xxh)?;
        let n_out = m.orig_r;
        let n_in = m.orig_c;
        let nblk = n_in / 32;
        let mut out = vec![0u8; n_out * nblk * 34];
        for r in 0..n_out {
            for b in 0..nblk {
                let arr: &[f32; 32] = vals[r * n_in + b * 32..r * n_in + (b + 1) * 32].try_into().unwrap();
                dequant::quantize_32_to_q8_0(arr, &mut out[(r * nblk + b) * 34..(r * nblk + b + 1) * 34]);
            }
        }
        Ok((out, n_out, n_in))
    }
}

pub struct TfqIndex {
    layer_shards: HashMap<usize, PathBuf>,
}

impl TfqIndex {
    pub fn try_load(dir: &Path) -> Result<Option<Self>> {
        if !dir.is_dir() {
            return Ok(None);
        }
        let mut layer_shards = HashMap::new();
        for ent in std::fs::read_dir(dir)?.flatten() {
            let p = ent.path();
            if !p.is_file() {
                continue;
            }
            let Some(fname) = p.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if let Some(rest) = fname.strip_prefix("moe_L").and_then(|s| s.strip_suffix(".tffp6")) {
                if let Ok(li) = rest.parse::<usize>() {
                    layer_shards.insert(li, p);
                }
            }
        }
        if layer_shards.is_empty() {
            return Ok(None);
        }
        Ok(Some(Self { layer_shards }))
    }

    pub fn has_layer(&self, li: usize) -> bool {
        self.layer_shards.contains_key(&li)
    }

    pub fn layer_path(&self, li: usize) -> Option<&Path> {
        self.layer_shards.get(&li).map(|p| p.as_path())
    }

    pub fn load_layer_moe_q4(
        &self,
        li: usize,
        n_exp: usize,
        shared_fmt: LinearFormat,
    ) -> Result<(DevBuf, DevBuf, DevBuf, usize, usize, usize, Option<(GpuLinear, GpuLinear, GpuLinear)>)> {
        let path = self
            .layer_path(li)
            .ok_or_else(|| anyhow!("missing moe_L{li:02}.tffp6 shard"))?;
        let shard = Tfp6Shard::open(path)?;
        let verify_xxh = std::env::var("RAD_TFQ_VERIFY_XXH").map(|v| v == "1").unwrap_or(false);
        let m0 = shard
            .meta("e000.gate")
            .ok_or_else(|| anyhow!("missing e000.gate in {:?}", path))?;
        let n_ff = m0.orig_r;
        let n_embd = m0.orig_c;
        let mut actual_exp = n_exp;
        if actual_exp == 0 {
            actual_exp = (0..1024)
                .take_while(|&e| shard.has_tensor(&format!("e{e:03}.gate")))
                .count();
        }
        if actual_exp == 0 || (n_embd & 31) != 0 || (n_ff & 31) != 0 {
            anyhow::bail!("invalid tfq moe dims exp={actual_exp} n_ff={n_ff} n_embd={n_embd}");
        }
        let load_proj = |proj: &str, n_out: usize, n_in: usize| -> Result<DevBuf> {
            let nblk = n_in / 32;
            let exp_q8_bytes = n_out * nblk * 34;
            let exp_q4_bytes = n_out * q4_soa_row_bytes(nblk);
            let dst = dev_alloc((actual_exp * exp_q4_bytes).max(16))?;
            let chunk = 32usize.min(actual_exp.max(1));
            let mut tmp_q8 = dev_alloc((chunk * exp_q8_bytes).max(16))?;
            let mut host_q8 = vec![0u8; chunk * exp_q8_bytes];
            let mut e0 = 0usize;
            while e0 < actual_exp {
                let cnt = (actual_exp - e0).min(chunk);
                let active = &mut host_q8[..cnt * exp_q8_bytes];
                let n_thr = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .min(12)
                    .min(cnt)
                    .max(1);
                let per = (cnt + n_thr - 1) / n_thr;
                let shard_ref = &shard;
                let mut err_slot: Option<anyhow::Error> = None;
                std::thread::scope(|sc| {
                    let mut handles = Vec::with_capacity(n_thr);
                    let mut rem = active;
                    let mut cur_e = e0;
                    let end_e = e0 + cnt;
                    while cur_e < end_e {
                        let take = (end_e - cur_e).min(per);
                        let (part, rest) = rem.split_at_mut(take * exp_q8_bytes);
                        rem = rest;
                        let start = cur_e;
                        cur_e += take;
                        handles.push(sc.spawn(move || -> Result<()> {
                            for i in 0..take {
                                let ei = start + i;
                                let tname = format!("e{ei:03}.{proj}");
                                let (q8, r_out, c_in) = shard_ref.decode_q8_0(&tname, verify_xxh)?;
                                if r_out != n_out || c_in != n_in {
                                    anyhow::bail!("tfq shape mismatch {tname}: ({r_out},{c_in}) != ({n_out},{n_in})");
                                }
                                part[i * exp_q8_bytes..(i + 1) * exp_q8_bytes].copy_from_slice(&q8);
                            }
                            Ok(())
                        }));
                    }
                    for h in handles {
                        if let Ok(Err(e)) = h.join() {
                            if err_slot.is_none() {
                                err_slot = Some(e);
                            }
                        }
                    }
                });
                if let Some(e) = err_slot {
                    return Err(e);
                }
                dev_copy_from(&mut tmp_q8, &host_q8[..cnt * exp_q8_bytes], None)?;
                unsafe {
                    let dp = (dst.ptr as *mut u8).add(e0 * exp_q4_bytes);
                    let rc = crate::ops::rad_q8_0_to_q4_0(
                        std::ptr::null_mut(),
                        tmp_q8.ptr as *const u8,
                        dp,
                        cnt * n_out,
                        nblk as i32,
                    );
                    if rc != 0 {
                        anyhow::bail!("rad_q8_0_to_q4_0 tfq failed rc={rc}");
                    }
                    rad_hip::hipStreamSynchronize(std::ptr::null_mut());
                }
                e0 += cnt;
            }
            Ok(dst)
        };
        let w_gate = load_proj("gate", n_ff, n_embd)?;
        let w_up = load_proj("up", n_ff, n_embd)?;
        let w_down = load_proj("down", n_embd, n_ff)?;
        let shared = if shard.has_tensor("shared.gate")
            && shard.has_tensor("shared.up")
            && shard.has_tensor("shared.down")
        {
            let load_sh = |tname: &str| -> Result<GpuLinear> {
                let m = shard.meta(tname).ok_or_else(|| anyhow!("missing {tname}"))?;
                let n_out = m.orig_r;
                let n_in = m.orig_c;
                if shared_fmt == LinearFormat::F32 || (n_in & 31) != 0 {
                    let f = shard.decode_f32(tname, verify_xxh)?;
                    return Ok(GpuLinear { w: upload_f32(&f)?, bias: None, fmt: LinearFormat::F32, n_out, n_in, lora: Vec::new() });
                }
                let (q8, _, _) = shard.decode_q8_0(tname, verify_xxh)?;
                if shared_fmt == LinearFormat::Q4_0 {
                    let buf = convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?;
                    Ok(GpuLinear { w: buf, bias: None, fmt: LinearFormat::Q4_0, n_out, n_in, lora: Vec::new() })
                } else {
                    Ok(GpuLinear { w: upload_bytes(&q8)?, bias: None, fmt: LinearFormat::Q8_0, n_out, n_in, lora: Vec::new() })
                }
            };
            Some((load_sh("shared.gate")?, load_sh("shared.up")?, load_sh("shared.down")?))
        } else {
            None
        };
        Ok((w_gate, w_up, w_down, actual_exp, n_ff, n_embd, shared))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tfp6_normative_vectors_bit_exact() {
        let cases: &[(u32, &[u32], u64, i64, i64)] = &[
            (
                3,
                &[
                    0xdbfa27b5, 0xddfee48f, 0x3cfa8610, 0x9ccbaca2,
                    0xf6a1b10a, 0xf1115a90, 0xf774d7f6, 0xae7aff1b,
                    0xe43303c2, 0xb4afdf01, 0x68a0e9ae, 0x0a1e0beb,
                ],
                0xd0e43863801faa1a,
                193,
                18097,
            ),
            (
                4,
                &[
                    0xa445b598, 0x7fd76471, 0x83c7d229, 0x319e27c3,
                    0xbd5820d4, 0xbaf7c0b3, 0x9ed2c2d1, 0x08b49a2c,
                    0xd1c15ff4, 0xa236244e, 0x775d9bba, 0x09b03c39,
                    0x10253fe3, 0xfb4a6017, 0x859bdcb7, 0xfe416621,
                ],
                0x632d0560c2e052fd,
                -184,
                22046,
            ),
            (
                5,
                &[
                    0x074e9496, 0x30123e25, 0x4d76b1e6, 0x798b3772,
                    0x3877a9b0, 0x9cd90ab0, 0xefeb31ab, 0x161feeb3,
                    0x3f5fa116, 0x422bd41d, 0x549362eb, 0x44592a2f,
                    0xd45b5780, 0x7f5cbbf4, 0x3cba8668, 0x24c58815,
                    0x1dcda988, 0x388f7f0f, 0xfa427cff, 0xd8f1ce6e,
                ],
                0xf0ef198420730ece,
                456,
                27344,
            ),
        ];
        for &(r2, words, exp_xxh, exp_sum, exp_l2) in cases {
            let mut out = [0i8; 256];
            decode_tile_i8(words, r2, &mut out).unwrap();
            let raw: &[u8] = unsafe { std::slice::from_raw_parts(out.as_ptr() as *const u8, 256) };
            assert_eq!(xxh64(raw, 0), exp_xxh, "xxh64 mismatch for rate_x2={r2}");
            let sum: i64 = out.iter().map(|&v| v as i64).sum();
            let l2: i64 = out.iter().map(|&v| (v as i64) * (v as i64)).sum();
            assert_eq!(sum, exp_sum, "sum mismatch for rate_x2={r2}");
            assert_eq!(l2, exp_l2, "l2 mismatch for rate_x2={r2}");
        }
    }

    #[test]
    fn tfp6_real_shard_smoke() {
        let Ok(path) = std::env::var("RAD_TFQ_REAL_SHARD") else {
            return;
        };
        let shard = Tfp6Shard::open(std::path::Path::new(&path)).unwrap();
        assert_eq!(shard.metas.len(), 771);
        for name in ["e000.gate", "e000.up", "e000.down", "e255.down", "shared.gate", "shared.up", "shared.down"] {
            let vals = shard.decode_f32(name, true).unwrap();
            assert!(!vals.is_empty());
            let mut sq = 0.0f64;
            for &v in &vals {
                assert!(v.is_finite(), "non-finite value in {name}");
                sq += (v as f64) * (v as f64);
            }
            let rms = (sq / vals.len() as f64).sqrt();
            assert!(rms > 1e-4 && rms < 1.0, "unexpected rms {rms} for {name}");
        }
        let (q8, r, c) = shard.decode_q8_0("shared.gate", true).unwrap();
        assert!(r > 0 && c > 0 && q8.len() == r * (c / 32) * 34);
    }
}
