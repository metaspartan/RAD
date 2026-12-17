use crate::device::{BlackholeBoard, BlackholeSpec};
use crate::tile::{bf16_to_f32, decode_bfp8_tiles, encode_bfp8_tiles, f32_to_bf16};

pub struct BlackholeEngine {
    pub spec: BlackholeSpec,
}

impl BlackholeEngine {
    pub fn new(board: BlackholeBoard) -> Self {
        Self { spec: board.spec() }
    }

    pub fn matmul_bfp8_tiled(
        &self,
        a: &[f32],
        b_bfp8_tiles: &[u8],
        m: usize,
        k: usize,
        n: usize,
        fuse_silu: bool,
    ) -> Vec<f32> {
        let b = decode_bfp8_tiles(b_bfp8_tiles, k, n);
        let mut c = vec![0.0f32; m * n];
        for i in 0..m {
            let a_row = &a[i * k..(i + 1) * k];
            let c_row = &mut c[i * n..(i + 1) * n];
            for p in 0..k {
                let av = bf16_to_f32(f32_to_bf16(a_row[p]));
                let b_row = &b[p * n..(p + 1) * n];
                for j in 0..n {
                    c_row[j] += av * b_row[j];
                }
            }
            if fuse_silu {
                for v in c_row.iter_mut() {
                    *v = *v / (1.0 + (-*v).exp());
                }
            }
        }
        c
    }

    pub fn rmsnorm_rope_tiled(
        &self,
        x: &mut [f32],
        weight: &[f32],
        cos_tab: Option<&[f32]>,
        sin_tab: Option<&[f32]>,
        seq: usize,
        dim: usize,
        head_dim: usize,
        eps: f32,
    ) {
        let n_heads = dim / head_dim;
        let half = head_dim / 2;
        for s in 0..seq {
            let row = &mut x[s * dim..(s + 1) * dim];
            let mut ss = 0.0f32;
            for &v in row.iter() {
                ss += v * v;
            }
            let inv = 1.0 / (ss / dim as f32 + eps).sqrt();
            for i in 0..dim {
                row[i] = row[i] * inv * weight[i];
            }
            if let (Some(ct), Some(st)) = (cos_tab, sin_tab) {
                let cs = &ct[s * half..(s + 1) * half];
                let sn = &st[s * half..(s + 1) * half];
                for h in 0..n_heads {
                    let hr = &mut row[h * head_dim..(h + 1) * head_dim];
                    for i in 0..half {
                        let a = hr[i];
                        let b = hr[i + half];
                        hr[i] = a * cs[i] - b * sn[i];
                        hr[i + half] = b * cs[i] + a * sn[i];
                    }
                }
            }
        }
    }

    pub fn swiglu_tiled(&self, gate: &[f32], up: &[f32]) -> Vec<f32> {
        gate.iter()
            .zip(up.iter())
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect()
    }

    pub fn sdpa_tiled(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        seq_q: usize,
        seq_kv: usize,
        head_dim: usize,
        causal: bool,
    ) -> Vec<f32> {
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut out = vec![0.0f32; seq_q * head_dim];
        let tile_kv = 32usize;
        for qi in 0..seq_q {
            let q_row = &q[qi * head_dim..(qi + 1) * head_dim];
            let mut m_run = f32::NEG_INFINITY;
            let mut l_run = 0.0f32;
            let mut acc = vec![0.0f32; head_dim];
            let kv_end = if causal { (qi + 1).min(seq_kv) } else { seq_kv };
            let mut kb = 0usize;
            while kb < kv_end {
                let ke = (kb + tile_kv).min(kv_end);
                let mut scores = Vec::with_capacity(ke - kb);
                let mut m_blk = f32::NEG_INFINITY;
                for kj in kb..ke {
                    let k_row = &k[kj * head_dim..(kj + 1) * head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_row[d] * k_row[d];
                    }
                    let sc = dot * scale;
                    if sc > m_blk {
                        m_blk = sc;
                    }
                    scores.push(sc);
                }
                let m_new = m_run.max(m_blk);
                let alpha = if m_run.is_finite() { (m_run - m_new).exp() } else { 0.0 };
                l_run *= alpha;
                for a in acc.iter_mut() {
                    *a *= alpha;
                }
                for (idx, &sc) in scores.iter().enumerate() {
                    let p = (sc - m_new).exp();
                    l_run += p;
                    let v_row = &v[(kb + idx) * head_dim..(kb + idx + 1) * head_dim];
                    for d in 0..head_dim {
                        acc[d] += p * v_row[d];
                    }
                }
                m_run = m_new;
                kb = ke;
            }
            let inv_l = if l_run > 0.0 { 1.0 / l_run } else { 0.0 };
            let o_row = &mut out[qi * head_dim..(qi + 1) * head_dim];
            for d in 0..head_dim {
                o_row[d] = acc[d] * inv_l;
            }
        }
        out
    }

    pub fn fwht16_inplace(block: &mut [f32; 16]) {
        let mut h = 1usize;
        while h < 16 {
            let mut i = 0usize;
            while i < 16 {
                for j in i..i + h {
                    let x = block[j];
                    let y = block[j + h];
                    block[j] = x + y;
                    block[j + h] = x - y;
                }
                i += h * 2;
            }
            h *= 2;
        }
        let norm = 0.25f32;
        for v in block.iter_mut() {
            *v *= norm;
        }
    }

    pub fn exl3_dequant_fwht16(&self, trellis_states: &[u16], scales: &[f32]) -> Vec<f32> {
        let n_blocks = trellis_states.len() / 16;
        let mut out = vec![0.0f32; n_blocks * 16];
        for b in 0..n_blocks {
            let mut blk = [0.0f32; 16];
            for i in 0..16 {
                let st = trellis_states[b * 16 + i] as u32;
                let h = st.wrapping_mul(0x9E37_79B9) ^ (st >> 7);
                let signed = ((h & 0xFFFF) as i16) as f32 / 32768.0;
                blk[i] = signed;
            }
            Self::fwht16_inplace(&mut blk);
            let sc = scales.get(b).copied().unwrap_or(1.0);
            for i in 0..16 {
                out[b * 16 + i] = bf16_to_f32(f32_to_bf16(blk[i] * sc));
            }
        }
        out
    }
}

pub struct P300x2DualMesh {
    pub chip0: BlackholeEngine,
    pub chip1: BlackholeEngine,
}

impl P300x2DualMesh {
    pub fn new() -> Self {
        Self {
            chip0: BlackholeEngine::new(BlackholeBoard::P300x2),
            chip1: BlackholeEngine::new(BlackholeBoard::P300x2),
        }
    }

    pub fn shard_weight_columns_bfp8(w_full: &[f32], k: usize, n: usize) -> (Vec<u8>, Vec<u8>) {
        assert!(n % 2 == 0, "p300x2 TP=2 column sharding requires even N");
        let n_half = n / 2;
        let mut w0 = vec![0.0f32; k * n_half];
        let mut w1 = vec![0.0f32; k * n_half];
        for r in 0..k {
            w0[r * n_half..(r + 1) * n_half].copy_from_slice(&w_full[r * n..r * n + n_half]);
            w1[r * n_half..(r + 1) * n_half].copy_from_slice(&w_full[r * n + n_half..(r + 1) * n]);
        }
        (
            encode_bfp8_tiles(&w0, k, n_half),
            encode_bfp8_tiles(&w1, k, n_half),
        )
    }

    pub fn shard_weight_rows_bfp8(w_full: &[f32], k: usize, n: usize) -> (Vec<u8>, Vec<u8>) {
        assert!(k % 2 == 0, "p300x2 TP=2 row sharding requires even K");
        let k_half = k / 2;
        let w0 = &w_full[0..k_half * n];
        let w1 = &w_full[k_half * n..k * n];
        (
            encode_bfp8_tiles(w0, k_half, n),
            encode_bfp8_tiles(w1, k_half, n),
        )
    }

    pub fn ring_allreduce_sum(buf0: &mut [f32], buf1: &mut [f32]) {
        assert_eq!(buf0.len(), buf1.len());
        for i in 0..buf0.len() {
            let s = buf0[i] + buf1[i];
            buf0[i] = s;
            buf1[i] = s;
        }
    }

    pub fn tp2_row_parallel_linear(
        &self,
        x_full: &[f32],
        w0_bfp8: &[u8],
        w1_bfp8: &[u8],
        m: usize,
        k: usize,
        n: usize,
    ) -> Vec<f32> {
        let k_half = k / 2;
        let mut x0 = vec![0.0f32; m * k_half];
        let mut x1 = vec![0.0f32; m * k_half];
        for r in 0..m {
            x0[r * k_half..(r + 1) * k_half].copy_from_slice(&x_full[r * k..r * k + k_half]);
            x1[r * k_half..(r + 1) * k_half].copy_from_slice(&x_full[r * k + k_half..(r + 1) * k]);
        }
        let mut y0 = self.chip0.matmul_bfp8_tiled(&x0, w0_bfp8, m, k_half, n, false);
        let mut y1 = self.chip1.matmul_bfp8_tiled(&x1, w1_bfp8, m, k_half, n, false);
        Self::ring_allreduce_sum(&mut y0, &mut y1);
        y0
    }
}

impl Default for P300x2DualMesh {
    fn default() -> Self {
        Self::new()
    }
}
