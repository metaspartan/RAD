pub struct MusicParams<'a> {
    pub prompt: &'a str,
    pub lyrics: Option<&'a str>,
    pub duration_seconds: f32,
    pub steps: usize,
    pub guidance_scale: f32,
    pub bpm: Option<f32>,
    pub seed: u64,
    pub midi_pitches: Option<&'a [u8]>,
}

struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e37_79b9_7f4a_7c15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn randn(&mut self) -> f32 {
        let u1 = (((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)).max(1e-12);
        let u2 = ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }
}

pub fn rectified_flow_sigmas(steps: usize, shift: f32) -> Vec<f32> {
    let n = steps.max(1);
    let mut out = Vec::with_capacity(n + 1);
    for i in 0..n {
        let s = if n == 1 {
            1.0f32
        } else {
            1.0f32 - (i as f32) / (n as f32)
        };
        let shifted = (shift * s) / (1.0f32 + (shift - 1.0f32) * s);
        out.push(shifted);
    }
    out.push(0.0f32);
    out
}

pub fn pingpong_step(x: &mut [f32], denoised: &[f32], t: f32, t_next: f32, seed: u64) {
    let mut rng = Rng64::new(seed ^ ((t.to_bits() as u64) << 16));
    let one_m = 1.0 - t_next;
    for i in 0..x.len() {
        let eps = if t_next > 1e-6 { rng.randn() } else { 0.0 };
        x[i] = one_m * denoised[i] + t_next * eps;
    }
}

pub fn euler_flow_step(x: &mut [f32], v_pred: &[f32], t: f32, t_next: f32) {
    let dt = t_next - t;
    for i in 0..x.len() {
        x[i] += dt * v_pred[i];
    }
}

pub fn encode_midi_state_128(pitches: &[u8]) -> [u8; 128] {
    let mut state = [0u8; 128];
    for &p in pitches {
        let idx = (p as usize).min(127);
        state[idx] = 3;
    }
    state
}
