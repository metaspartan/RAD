pub struct FlowMatchEulerScheduler {
    pub shift: f32,
    pub sigmas: Vec<f32>,
}

impl FlowMatchEulerScheduler {
    pub fn new(shift: f32, num_steps: usize) -> Self {
        let n = num_steps.max(1);
        let mut sigmas = Vec::with_capacity(n + 1);
        for i in 0..n {
            let s = if n == 1 {
                1.0f32
            } else {
                1.0f32 - (i as f32) * (1.0f32 - 1.0f32 / (n as f32)) / ((n - 1) as f32)
            };
            let shifted = (shift * s) / (1.0f32 + (shift - 1.0f32) * s);
            sigmas.push(shifted);
        }
        sigmas.push(0.0f32);
        Self { shift, sigmas }
    }

    pub fn new_flux2(img_seq_len: usize, num_steps: usize) -> Self {
        let n = num_steps.max(1);
        let a1 = 8.73809524e-05f32;
        let b1 = 1.89833333f32;
        let a2 = 0.00016927f32;
        let b2 = 0.45666666f32;
        let seq = img_seq_len as f32;
        let mu = if img_seq_len > 4300 {
            a2 * seq + b2
        } else {
            let m_200 = a2 * seq + b2;
            let m_10 = a1 * seq + b1;
            let a = (m_200 - m_10) / 190.0f32;
            let b = m_200 - 200.0f32 * a;
            a * (n as f32) + b
        };
        let exp_mu = mu.exp();
        let mut sigmas = Vec::with_capacity(n + 1);
        for i in 0..n {
            let s = 1.0f32 - (i as f32) / (n as f32);
            let shifted = exp_mu / (exp_mu + (1.0f32 / s.max(1e-6) - 1.0f32));
            sigmas.push(shifted);
        }
        sigmas.push(0.0f32);
        Self { shift: exp_mu, sigmas }
    }

    pub fn from_sigmas(raw: &[f32]) -> Self {
        let mut sigmas = raw.to_vec();
        if sigmas.last().copied().unwrap_or(1.0) != 0.0 {
            sigmas.push(0.0f32);
        }
        Self { shift: 1.0, sigmas }
    }

    pub fn new_qwen21(img_seq_len: usize, num_steps: usize) -> Self {
        let n = num_steps.max(1);
        let m = (0.9f32 - 0.5f32) / (8192.0f32 - 256.0f32);
        let b = 0.5f32 - m * 256.0f32;
        let mu = (img_seq_len as f32) * m + b;
        let exp_mu = mu.exp();
        let mut sigmas = Vec::with_capacity(n + 1);
        for i in 0..n {
            let s = if n == 1 {
                1.0f32
            } else {
                1.0f32 - (i as f32) * (1.0f32 - 1.0f32 / (n as f32)) / ((n - 1) as f32)
            };
            let shifted = exp_mu / (exp_mu + (1.0f32 / s.max(1e-6) - 1.0f32));
            sigmas.push(shifted);
        }
        let shift_terminal = 0.02f32;
        let last_omz = 1.0f32 - *sigmas.last().unwrap_or(&0.02);
        let scale_factor = last_omz / (1.0f32 - shift_terminal);
        for s in &mut sigmas {
            *s = 1.0f32 - (1.0f32 - *s) / scale_factor;
        }
        sigmas.push(0.0f32);
        Self { shift: exp_mu, sigmas }
    }

    pub fn new_ideogram46(img_seq_len: usize, num_steps: usize) -> Self {
        let n = num_steps.max(1);
        let res_ratio = ((img_seq_len as f32) / 4096.0).max(0.25);
        let shift = (1.25f32 + 0.25f32 * res_ratio.ln()).exp();
        let mut sigmas = Vec::with_capacity(n + 1);
        for i in 0..n {
            let u = 1.0f32 - (i as f32) / (n as f32);
            let shifted = (shift * u) / (1.0f32 + (shift - 1.0f32) * u);
            sigmas.push(shifted);
        }
        sigmas.push(0.0f32);
        Self { shift, sigmas }
    }

    pub fn step_info(&self, i: usize) -> (f32, f32, f32) {
        let t = self.sigmas[i];
        let t_next = self.sigmas[i + 1];
        let dt = t_next - t;
        (t, t_next, dt)
    }
}

pub fn sinusoidal_timestep_embed(t_scaled: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0.0f32; dim];
    let log_max = 10000.0f64.ln();
    for i in 0..half {
        let freq = (-log_max * (i as f64) / (half as f64)).exp();
        let ang = (t_scaled as f64) * freq;
        out[i] = ang.cos() as f32;
        out[half + i] = ang.sin() as f32;
    }
    out
}

pub fn build_4d_rope_tables(
    ids: &[[f32; 4]],
    axes_dims: [usize; 4],
    theta: f32,
) -> (Vec<f32>, Vec<f32>) {
    let seq_len = ids.len();
    let dh: usize = axes_dims.iter().sum();
    let mut cos_tbl = vec![0.0f32; seq_len * dh];
    let mut sin_tbl = vec![0.0f32; seq_len * dh];
    let mut freqs: Vec<Vec<f64>> = Vec::with_capacity(4);
    for ax in 0..4 {
        let d = axes_dims[ax];
        let half = d / 2;
        let mut f = Vec::with_capacity(half);
        for i in 0..half {
            f.push(1.0f64 / (theta as f64).powf((2 * i) as f64 / (d as f64)));
        }
        freqs.push(f);
    }
    for (t, coord) in ids.iter().enumerate() {
        let base = t * dh;
        let mut off = 0usize;
        for ax in 0..4 {
            let pos = coord[ax] as f64;
            for &fr in &freqs[ax] {
                let ang = pos * fr;
                let c = ang.cos() as f32;
                let s = ang.sin() as f32;
                cos_tbl[base + off] = c;
                cos_tbl[base + off + 1] = c;
                sin_tbl[base + off] = s;
                sin_tbl[base + off + 1] = s;
                off += 2;
            }
        }
    }
    (cos_tbl, sin_tbl)
}

pub fn make_text_ids(seq_len: usize) -> Vec<[f32; 4]> {
    (0..seq_len).map(|i| [0.0, 0.0, 0.0, i as f32]).collect()
}

pub fn make_image_ids(lat_h: usize, lat_w: usize, rope_scale: f32, l_coord: f32) -> Vec<[f32; 4]> {
    let mut ids = Vec::with_capacity(lat_h * lat_w);
    for h in 0..lat_h {
        for w in 0..lat_w {
            ids.push([0.0, (h as f32) * rope_scale, (w as f32) * rope_scale, l_coord]);
        }
    }
    ids
}

pub fn make_flux2_cond_ids(lat_h: usize, lat_w: usize, t_coord: f32) -> Vec<[f32; 4]> {
    let mut ids = Vec::with_capacity(lat_h * lat_w);
    for h in 0..lat_h {
        for w in 0..lat_w {
            ids.push([t_coord, h as f32, w as f32, 0.0]);
        }
    }
    ids
}

pub fn make_zimage_cap_ids(cap_pad_len: usize) -> Vec<[f32; 4]> {
    (1..=cap_pad_len).map(|i| [i as f32, 0.0, 0.0, 0.0]).collect()
}

pub fn make_zimage_img_ids(lat_h: usize, lat_w: usize, cap_pad_len: usize, img_pad_len: usize) -> Vec<[f32; 4]> {
    let mut ids = Vec::with_capacity(img_pad_len);
    let t = (cap_pad_len + 1) as f32;
    for h in 0..lat_h {
        for w in 0..lat_w {
            ids.push([t, h as f32, w as f32, 0.0]);
        }
    }
    while ids.len() < img_pad_len {
        ids.push([0.0, 0.0, 0.0, 0.0]);
    }
    ids
}

pub fn make_qwen21_txt_ids(txt_len: usize) -> Vec<[f32; 4]> {
    (0..txt_len).map(|i| [i as f32, i as f32, i as f32, 0.0]).collect()
}

pub fn make_qwen21_img_ids(txt_len: usize, lat_h: usize, lat_w: usize) -> Vec<[f32; 4]> {
    let mut ids = Vec::with_capacity(lat_h * lat_w);
    let f = txt_len as f32;
    let h0 = -((lat_h - lat_h / 2) as isize);
    let w0 = -((lat_w - lat_w / 2) as isize);
    for h in 0..lat_h {
        for w in 0..lat_w {
            ids.push([f, (h0 + h as isize) as f32, (w0 + w as isize) as f32, 0.0]);
        }
    }
    ids
}

pub struct SplitMixRng(u64);

impl SplitMixRng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e37_79b9_7f4a_7c15))
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn next_f64(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        u.max(1e-12)
    }

    pub fn fill_randn(&mut self, out: &mut [f32]) {
        let mut i = 0usize;
        while i < out.len() {
            let u1 = self.next_f64();
            let u2 = self.next_f64();
            let r = (-2.0 * u1.ln()).sqrt();
            let th = std::f64::consts::TAU * u2;
            out[i] = (r * th.cos()) as f32;
            if i + 1 < out.len() {
                out[i + 1] = (r * th.sin()) as f32;
            }
            i += 2;
        }
    }
}
