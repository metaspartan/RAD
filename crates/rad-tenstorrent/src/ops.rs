use crate::device::{BlackholeBoard, BlackholeSpec};
use crate::tile::{
    bf16_to_f32, decode_bfp4_tiles, decode_bfp8_tiles, encode_bfp4_tiles, encode_bfp8_tiles,
    f32_to_bf16,
};
#[cfg(unix)]
use std::sync::OnceLock;

#[cfg(unix)]
struct NativeTtOps {
    has_metalium: unsafe extern "C" fn() -> i32,
    device_count: unsafe extern "C" fn() -> i32,
    matmul_bfp8_dev: unsafe extern "C" fn(i32, *const f32, *const u8, *mut f32, i32, i32, i32, i32) -> i32,
    matmul_bfp4_dev: Option<unsafe extern "C" fn(i32, *const f32, *const u8, *mut f32, i32, i32, i32, i32) -> i32>,
    rmsnorm_rope_dev: unsafe extern "C" fn(i32, *mut f32, *const f32, *const f32, *const f32, i32, i32, i32, f32) -> i32,
    sdpa_dev: unsafe extern "C" fn(i32, *const f32, *const f32, *const f32, *mut f32, i32, i32, i32, i32) -> i32,
    exl3_dequant_dev: unsafe extern "C" fn(i32, *const u16, *const f32, *mut f32, i32) -> i32,
    allreduce_f32_dev: unsafe extern "C" fn(i32, i32, *mut f32, *mut f32, i32) -> i32,
}

#[cfg(unix)]
unsafe impl Send for NativeTtOps {}
#[cfg(unix)]
unsafe impl Sync for NativeTtOps {}

#[cfg(unix)]
extern "C" {
    fn dlopen(filename: *const std::ffi::c_char, flags: i32) -> *mut std::ffi::c_void;
    fn dlsym(handle: *mut std::ffi::c_void, symbol: *const std::ffi::c_char) -> *mut std::ffi::c_void;
}

#[cfg(unix)]
static NATIVE_OPS: OnceLock<Option<NativeTtOps>> = OnceLock::new();

#[cfg(unix)]
fn load_native_ops() -> Option<&'static NativeTtOps> {
    NATIVE_OPS
        .get_or_init(|| {
            let mut candidates: Vec<String> = Vec::new();
            if let Ok(p) = std::env::var("RAD_TT_OPS_LIB") {
                if !p.trim().is_empty() {
                    candidates.push(p);
                }
            }
            candidates.push("kernels/tenstorrent/librad_tt_ops.so".to_string());
            candidates.push("./librad_tt_ops.so".to_string());
            candidates.push("librad_tt_ops.so".to_string());
            for path in candidates {
                let Ok(cpath) = std::ffi::CString::new(path) else {
                    continue;
                };
                let handle = unsafe { dlopen(cpath.as_ptr(), 2) };
                if handle.is_null() {
                    continue;
                }
                let sym = |name: &[u8]| -> Option<*mut std::ffi::c_void> {
                    let cs = std::ffi::CStr::from_bytes_with_nul(name).ok()?;
                    let ptr = unsafe { dlsym(handle, cs.as_ptr()) };
                    if ptr.is_null() { None } else { Some(ptr) }
                };
                if let (Some(hm), Some(dc), Some(mm), Some(rn), Some(sd), Some(ex), Some(ar)) = (
                    sym(b"rad_tt_has_metalium\0"),
                    sym(b"rad_tt_device_count\0"),
                    sym(b"rad_tt_matmul_bfp8_dev\0"),
                    sym(b"rad_tt_rmsnorm_rope_dev\0"),
                    sym(b"rad_tt_sdpa_dev\0"),
                    sym(b"rad_tt_exl3_dequant_fwht16_dev\0"),
                    sym(b"rad_tt_tp2_allreduce_f32_dev\0"),
                ) {
                    let mm4 = sym(b"rad_tt_matmul_bfp4_dev\0");
                    return unsafe {
                        Some(NativeTtOps {
                            has_metalium: std::mem::transmute(hm),
                            device_count: std::mem::transmute(dc),
                            matmul_bfp8_dev: std::mem::transmute(mm),
                            matmul_bfp4_dev: mm4.map(|p| std::mem::transmute(p)),
                            rmsnorm_rope_dev: std::mem::transmute(rn),
                            sdpa_dev: std::mem::transmute(sd),
                            exl3_dequant_dev: std::mem::transmute(ex),
                            allreduce_f32_dev: std::mem::transmute(ar),
                        })
                    };
                }
            }
            None
        })
        .as_ref()
}

pub struct BlackholeEngine {
    pub spec: BlackholeSpec,
    pub dev_id: i32,
}

impl BlackholeEngine {
    pub fn new(board: BlackholeBoard) -> Self {
        Self { spec: board.spec(), dev_id: 0 }
    }

    pub fn on_device(board: BlackholeBoard, dev_id: i32) -> Self {
        Self { spec: board.spec(), dev_id }
    }

    pub fn native_bridge_available(&self) -> bool {
        #[cfg(unix)]
        {
            load_native_ops().is_some()
        }
        #[cfg(not(unix))]
        {
            false
        }
    }

    pub fn native_metalium_active(&self) -> bool {
        #[cfg(unix)]
        {
            if let Some(ops) = load_native_ops() {
                return unsafe { (ops.has_metalium)() != 0 && (ops.device_count)() > self.dev_id };
            }
            false
        }
        #[cfg(not(unix))]
        {
            false
        }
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
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            let mut c = vec![0.0f32; m * n];
            let rc = unsafe {
                (ops.matmul_bfp8_dev)(
                    self.dev_id,
                    a.as_ptr(),
                    b_bfp8_tiles.as_ptr(),
                    c.as_mut_ptr(),
                    m as i32,
                    k as i32,
                    n as i32,
                    if fuse_silu { 1 } else { 0 },
                )
            };
            if rc == 0 {
                return c;
            }
        }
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

    pub fn matmul_bfp4_tiled(
        &self,
        a: &[f32],
        b_bfp4_tiles: &[u8],
        m: usize,
        k: usize,
        n: usize,
        fuse_silu: bool,
    ) -> Vec<f32> {
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(fn4) = ops.matmul_bfp4_dev {
                let mut c = vec![0.0f32; m * n];
                let rc = unsafe {
                    fn4(
                        self.dev_id,
                        a.as_ptr(),
                        b_bfp4_tiles.as_ptr(),
                        c.as_mut_ptr(),
                        m as i32,
                        k as i32,
                        n as i32,
                        if fuse_silu { 1 } else { 0 },
                    )
                };
                if rc == 0 {
                    return c;
                }
            }
        }
        let b = decode_bfp4_tiles(b_bfp4_tiles, k, n);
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
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            let cp = cos_tab.map(|s| s.as_ptr()).unwrap_or(std::ptr::null());
            let sp = sin_tab.map(|s| s.as_ptr()).unwrap_or(std::ptr::null());
            let rc = unsafe {
                (ops.rmsnorm_rope_dev)(
                    self.dev_id,
                    x.as_mut_ptr(),
                    weight.as_ptr(),
                    cp,
                    sp,
                    seq as i32,
                    dim as i32,
                    head_dim as i32,
                    eps,
                )
            };
            if rc == 0 {
                return;
            }
        }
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
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            let mut out = vec![0.0f32; seq_q * head_dim];
            let rc = unsafe {
                (ops.sdpa_dev)(
                    self.dev_id,
                    q.as_ptr(),
                    k.as_ptr(),
                    v.as_ptr(),
                    out.as_mut_ptr(),
                    seq_q as i32,
                    seq_kv as i32,
                    head_dim as i32,
                    if causal { 1 } else { 0 },
                )
            };
            if rc == 0 {
                return out;
            }
        }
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
        #[cfg(unix)]
        if n_blocks > 0 && scales.len() >= n_blocks {
            if let Some(ops) = load_native_ops() {
                let mut out = vec![0.0f32; n_blocks * 16];
                let rc = unsafe {
                    (ops.exl3_dequant_dev)(
                        self.dev_id,
                        trellis_states.as_ptr(),
                        scales.as_ptr(),
                        out.as_mut_ptr(),
                        n_blocks as i32,
                    )
                };
                if rc == 0 {
                    return out;
                }
            }
        }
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

pub struct DualBlackholeMesh {
    pub chip0: BlackholeEngine,
    pub chip1: BlackholeEngine,
}

pub type P300x2DualMesh = DualBlackholeMesh;

impl DualBlackholeMesh {
    pub fn new() -> Self {
        Self {
            chip0: BlackholeEngine::on_device(BlackholeBoard::P300x2, 0),
            chip1: BlackholeEngine::on_device(BlackholeBoard::P300x2, 1),
        }
    }

    pub fn p150a_pair() -> Self {
        Self {
            chip0: BlackholeEngine::on_device(BlackholeBoard::P150a, 0),
            chip1: BlackholeEngine::on_device(BlackholeBoard::P150a, 1),
        }
    }

    pub fn from_devices(board: BlackholeBoard, dev0: i32, dev1: i32) -> Self {
        Self {
            chip0: BlackholeEngine::on_device(board, dev0),
            chip1: BlackholeEngine::on_device(board, dev1),
        }
    }

    pub fn combined_gddr6_bytes(&self) -> u64 {
        self.chip0.spec.gddr6_bytes_per_asic + self.chip1.spec.gddr6_bytes_per_asic
    }

    pub fn combined_tensix_cores(&self) -> usize {
        self.chip0.spec.tensix_cores_per_asic + self.chip1.spec.tensix_cores_per_asic
    }

    pub fn shard_weight_columns_bfp8(w_full: &[f32], k: usize, n: usize) -> (Vec<u8>, Vec<u8>) {
        assert!(n % 2 == 0, "TP=2 column sharding requires even N");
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
        assert!(k % 2 == 0, "TP=2 row sharding requires even K");
        let k_half = k / 2;
        let w0 = &w_full[0..k_half * n];
        let w1 = &w_full[k_half * n..k * n];
        (
            encode_bfp8_tiles(w0, k_half, n),
            encode_bfp8_tiles(w1, k_half, n),
        )
    }

    pub fn shard_weight_columns_bfp4(w_full: &[f32], k: usize, n: usize) -> (Vec<u8>, Vec<u8>) {
        assert!(n % 2 == 0, "TP=2 column sharding requires even N");
        let n_half = n / 2;
        let mut w0 = vec![0.0f32; k * n_half];
        let mut w1 = vec![0.0f32; k * n_half];
        for r in 0..k {
            w0[r * n_half..(r + 1) * n_half].copy_from_slice(&w_full[r * n..r * n + n_half]);
            w1[r * n_half..(r + 1) * n_half].copy_from_slice(&w_full[r * n + n_half..(r + 1) * n]);
        }
        (
            encode_bfp4_tiles(&w0, k, n_half),
            encode_bfp4_tiles(&w1, k, n_half),
        )
    }

    pub fn ring_allreduce_sum_devs(dev0: i32, dev1: i32, buf0: &mut [f32], buf1: &mut [f32]) {
        assert_eq!(buf0.len(), buf1.len());
        #[cfg(unix)]
        if !buf0.is_empty() {
            if let Some(ops) = load_native_ops() {
                let rc = unsafe {
                    (ops.allreduce_f32_dev)(dev0, dev1, buf0.as_mut_ptr(), buf1.as_mut_ptr(), buf0.len() as i32)
                };
                if rc == 0 {
                    return;
                }
            }
        }
        let _ = (dev0, dev1);
        for i in 0..buf0.len() {
            let s = buf0[i] + buf1[i];
            buf0[i] = s;
            buf1[i] = s;
        }
    }

    pub fn ring_allreduce_sum(buf0: &mut [f32], buf1: &mut [f32]) {
        Self::ring_allreduce_sum_devs(0, 1, buf0, buf1);
    }

    pub fn tp2_column_parallel_linear(
        &self,
        x_full: &[f32],
        w0_bfp8: &[u8],
        w1_bfp8: &[u8],
        m: usize,
        k: usize,
        n: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let n_half = n / 2;
        std::thread::scope(|sc| {
            let h0 = sc.spawn(|| self.chip0.matmul_bfp8_tiled(x_full, w0_bfp8, m, k, n_half, false));
            let h1 = sc.spawn(|| self.chip1.matmul_bfp8_tiled(x_full, w1_bfp8, m, k, n_half, false));
            (h0.join().unwrap(), h1.join().unwrap())
        })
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
        let (mut y0, mut y1) = std::thread::scope(|sc| {
            let h0 = sc.spawn(|| self.chip0.matmul_bfp8_tiled(&x0, w0_bfp8, m, k_half, n, false));
            let h1 = sc.spawn(|| self.chip1.matmul_bfp8_tiled(&x1, w1_bfp8, m, k_half, n, false));
            (h0.join().unwrap(), h1.join().unwrap())
        });
        Self::ring_allreduce_sum_devs(self.chip0.dev_id, self.chip1.dev_id, &mut y0, &mut y1);
        y0
    }

    pub fn tp2_swiglu_mlp(
        &self,
        x: &[f32],
        w_gate0: &[u8],
        w_gate1: &[u8],
        w_up0: &[u8],
        w_up1: &[u8],
        w_down0: &[u8],
        w_down1: &[u8],
        m: usize,
        d_model: usize,
        d_ff: usize,
    ) -> Vec<f32> {
        let ff_half = d_ff / 2;
        let (mut y0, mut y1) = std::thread::scope(|sc| {
            let h0 = sc.spawn(|| {
                let g0 = self.chip0.matmul_bfp8_tiled(x, w_gate0, m, d_model, ff_half, false);
                let u0 = self.chip0.matmul_bfp8_tiled(x, w_up0, m, d_model, ff_half, false);
                let a0 = self.chip0.swiglu_tiled(&g0, &u0);
                self.chip0.matmul_bfp8_tiled(&a0, w_down0, m, ff_half, d_model, false)
            });
            let h1 = sc.spawn(|| {
                let g1 = self.chip1.matmul_bfp8_tiled(x, w_gate1, m, d_model, ff_half, false);
                let u1 = self.chip1.matmul_bfp8_tiled(x, w_up1, m, d_model, ff_half, false);
                let a1 = self.chip1.swiglu_tiled(&g1, &u1);
                self.chip1.matmul_bfp8_tiled(&a1, w_down1, m, ff_half, d_model, false)
            });
            (h0.join().unwrap(), h1.join().unwrap())
        });
        Self::ring_allreduce_sum_devs(self.chip0.dev_id, self.chip1.dev_id, &mut y0, &mut y1);
        y0
    }
}

impl Default for DualBlackholeMesh {
    fn default() -> Self {
        Self::new()
    }
}
