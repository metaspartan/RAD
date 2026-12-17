const KECCAK_RC: [u64; 24] = [
    0x0000_0000_0000_0001, 0x0000_0000_0000_8082, 0x8000_0000_0000_808a, 0x8000_0000_8000_8000,
    0x0000_0000_0000_808b, 0x0000_0000_8000_0001, 0x8000_0000_8000_8081, 0x8000_0000_0000_8009,
    0x0000_0000_0000_008a, 0x0000_0000_0000_0088, 0x0000_0000_8000_8009, 0x0000_0000_8000_000a,
    0x0000_0000_8000_808b, 0x8000_0000_0000_008b, 0x8000_0000_0000_8089, 0x8000_0000_0000_8003,
    0x8000_0000_0000_8002, 0x8000_0000_0000_0080, 0x0000_0000_0000_800a, 0x8000_0000_8000_000a,
    0x8000_0000_8000_8081, 0x8000_0000_0000_8080, 0x0000_0000_8000_0001, 0x8000_0000_8000_8008,
];

const KECCAK_ROT: [u32; 25] = [
    0, 1, 62, 28, 27,
    36, 44, 6, 55, 20,
    3, 10, 43, 25, 39,
    41, 45, 15, 21, 8,
    18, 2, 61, 56, 14,
];

const KECCAK_PI: [usize; 25] = [
    0, 10, 20, 5, 15,
    16, 1, 11, 21, 6,
    7, 17, 2, 12, 22,
    23, 8, 18, 3, 13,
    14, 24, 9, 19, 4,
];

fn keccak_f1600(st: &mut [u64; 25]) {
    for &rc in &KECCAK_RC {
        let mut c = [0u64; 5];
        for x in 0..5 {
            c[x] = st[x] ^ st[x + 5] ^ st[x + 10] ^ st[x + 15] ^ st[x + 20];
        }
        let mut d = [0u64; 5];
        for x in 0..5 {
            d[x] = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
        }
        for y in 0..5 {
            for x in 0..5 {
                st[x + 5 * y] ^= d[x];
            }
        }
        let mut b = [0u64; 25];
        for i in 0..25 {
            b[KECCAK_PI[i]] = st[i].rotate_left(KECCAK_ROT[i]);
        }
        for y in 0..5 {
            let base = 5 * y;
            for x in 0..5 {
                st[base + x] = b[base + x] ^ ((!b[base + (x + 1) % 5]) & b[base + (x + 2) % 5]);
            }
        }
        st[0] ^= rc;
    }
}

struct KeccakSponge {
    state: [u64; 25],
    buf: [u8; 200],
    pos: usize,
    rate: usize,
    squeezing: bool,
}

impl KeccakSponge {
    fn new(rate: usize) -> Self {
        Self {
            state: [0u64; 25],
            buf: [0u8; 200],
            pos: 0,
            rate,
            squeezing: false,
        }
    }

    fn xor_block(&mut self) {
        for i in 0..(self.rate / 8) {
            let off = i * 8;
            let lane = u64::from_le_bytes([
                self.buf[off],
                self.buf[off + 1],
                self.buf[off + 2],
                self.buf[off + 3],
                self.buf[off + 4],
                self.buf[off + 5],
                self.buf[off + 6],
                self.buf[off + 7],
            ]);
            self.state[i] ^= lane;
        }
        keccak_f1600(&mut self.state);
        self.pos = 0;
    }

    fn absorb(&mut self, mut data: &[u8]) {
        while !data.is_empty() {
            let take = (self.rate - self.pos).min(data.len());
            self.buf[self.pos..self.pos + take].copy_from_slice(&data[..take]);
            self.pos += take;
            data = &data[take..];
            if self.pos == self.rate {
                self.xor_block();
            }
        }
    }

    fn finalize(&mut self, domain: u8) {
        self.buf[self.pos..self.rate].fill(0);
        self.buf[self.pos] ^= domain;
        self.buf[self.rate - 1] ^= 0x80;
        self.xor_block();
        self.squeezing = true;
        self.pos = self.rate;
    }

    fn squeeze(&mut self, out: &mut [u8]) {
        let mut off = 0;
        while off < out.len() {
            if self.pos == self.rate {
                for i in 0..(self.rate / 8) {
                    let b = self.state[i].to_le_bytes();
                    self.buf[i * 8..i * 8 + 8].copy_from_slice(&b);
                }
                self.pos = 0;
            }
            let take = (self.rate - self.pos).min(out.len() - off);
            out[off..off + take].copy_from_slice(&self.buf[self.pos..self.pos + take]);
            self.pos += take;
            off += take;
            if self.pos == self.rate && off < out.len() {
                keccak_f1600(&mut self.state);
            }
        }
    }
}

pub fn sha3_256(data: &[u8]) -> [u8; 32] {
    let mut sp = KeccakSponge::new(136);
    sp.absorb(data);
    sp.finalize(0x06);
    let mut out = [0u8; 32];
    sp.squeeze(&mut out);
    out
}

pub fn sha3_512(data: &[u8]) -> [u8; 64] {
    let mut sp = KeccakSponge::new(72);
    sp.absorb(data);
    sp.finalize(0x06);
    let mut out = [0u8; 64];
    sp.squeeze(&mut out);
    out
}

pub fn shake128(data: &[u8], out_len: usize) -> Vec<u8> {
    let mut sp = KeccakSponge::new(168);
    sp.absorb(data);
    sp.finalize(0x1F);
    let mut out = vec![0u8; out_len];
    sp.squeeze(&mut out);
    out
}

pub fn shake256(data: &[u8], out_len: usize) -> Vec<u8> {
    let mut sp = KeccakSponge::new(136);
    sp.absorb(data);
    sp.finalize(0x1F);
    let mut out = vec![0u8; out_len];
    sp.squeeze(&mut out);
    out
}

pub fn hmac_sha3_256(key: &[u8], data: &[u8]) -> [u8; 32] {
    let mut k_block = [0u8; 136];
    if key.len() > 136 {
        let h = sha3_256(key);
        k_block[..32].copy_from_slice(&h);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0u8; 136];
    let mut opad = [0u8; 136];
    for i in 0..136 {
        ipad[i] = k_block[i] ^ 0x36;
        opad[i] = k_block[i] ^ 0x5c;
    }
    let mut inner = KeccakSponge::new(136);
    inner.absorb(&ipad);
    inner.absorb(data);
    inner.finalize(0x06);
    let mut inner_hash = [0u8; 32];
    inner.squeeze(&mut inner_hash);

    let mut outer = KeccakSponge::new(136);
    outer.absorb(&opad);
    outer.absorb(&inner_hash);
    outer.finalize(0x06);
    let mut out = [0u8; 32];
    outer.squeeze(&mut out);
    out
}

pub fn hmac_sha3_512(key: &[u8], data: &[u8]) -> [u8; 64] {
    let mut k_block = [0u8; 72];
    if key.len() > 72 {
        let h = sha3_512(key);
        k_block[..64].copy_from_slice(&h);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0u8; 72];
    let mut opad = [0u8; 72];
    for i in 0..72 {
        ipad[i] = k_block[i] ^ 0x36;
        opad[i] = k_block[i] ^ 0x5c;
    }
    let mut inner = KeccakSponge::new(72);
    inner.absorb(&ipad);
    inner.absorb(data);
    inner.finalize(0x06);
    let mut inner_hash = [0u8; 64];
    inner.squeeze(&mut inner_hash);

    let mut outer = KeccakSponge::new(72);
    outer.absorb(&opad);
    outer.absorb(&inner_hash);
    outer.finalize(0x06);
    let mut out = [0u8; 64];
    outer.squeeze(&mut out);
    out
}

pub fn pbkdf2_hmac_sha3_512(password: &[u8], salt: &[u8], iters: u32) -> [u8; 64] {
    let mut msg = Vec::with_capacity(salt.len() + 4);
    msg.extend_from_slice(salt);
    msg.extend_from_slice(&1u32.to_be_bytes());
    let mut u = hmac_sha3_512(password, &msg);
    let mut out = u;
    for _ in 1..iters {
        u = hmac_sha3_512(password, &u);
        for i in 0..64 {
            out[i] ^= u[i];
        }
    }
    out
}

pub fn hkdf_sha3_256(ikm: &[u8], salt: &[u8], info: &[u8]) -> [u8; 32] {
    let prk = hmac_sha3_256(salt, ikm);
    let mut buf = Vec::with_capacity(info.len() + 1);
    buf.extend_from_slice(info);
    buf.push(1u8);
    hmac_sha3_256(&prk, &buf)
}

pub const MLKEM1024_EK_BYTES: usize = 1568;
pub const MLKEM1024_DK_BYTES: usize = 3168;
pub const MLKEM1024_CT_BYTES: usize = 1568;
pub const MLKEM1024_SS_BYTES: usize = 32;

const Q: u32 = 3329;
const K: usize = 4;
const N: usize = 256;
const INV_128_MOD_Q: u32 = 3303;

const fn bitrev7(mut x: usize) -> usize {
    let mut r = 0;
    let mut i = 0;
    while i < 7 {
        r = (r << 1) | (x & 1);
        x >>= 1;
        i += 1;
    }
    r
}

const fn pow_mod(mut base: u32, mut exp: usize, m: u32) -> u32 {
    let mut acc = 1u32;
    base %= m;
    while exp > 0 {
        if (exp & 1) == 1 {
            acc = (acc * base) % m;
        }
        base = (base * base) % m;
        exp >>= 1;
    }
    acc
}

const fn build_zetas() -> [u16; 128] {
    let mut out = [0u16; 128];
    let mut i = 0;
    while i < 128 {
        out[i] = pow_mod(17, bitrev7(i), Q) as u16;
        i += 1;
    }
    out
}

const fn build_gammas() -> [u16; 128] {
    let mut out = [0u16; 128];
    let mut i = 0;
    while i < 128 {
        out[i] = pow_mod(17, 2 * bitrev7(i) + 1, Q) as u16;
        i += 1;
    }
    out
}

const ZETAS: [u16; 128] = build_zetas();
const GAMMAS: [u16; 128] = build_gammas();

type Poly = [u16; N];

#[inline]
fn add_q(a: u16, b: u16) -> u16 {
    let s = a as u32 + b as u32;
    if s >= Q { (s - Q) as u16 } else { s as u16 }
}

#[inline]
fn sub_q(a: u16, b: u16) -> u16 {
    if a >= b { a - b } else { (a as u32 + Q - b as u32) as u16 }
}

#[inline]
fn mul_q(a: u16, b: u16) -> u16 {
    ((a as u32 * b as u32) % Q) as u16
}

fn ntt(a: &mut Poly) {
    let mut i = 1usize;
    let mut len = 128usize;
    while len >= 2 {
        let mut start = 0usize;
        while start < N {
            let zeta = ZETAS[i];
            i += 1;
            for j in start..start + len {
                let t = mul_q(zeta, a[j + len]);
                a[j + len] = sub_q(a[j], t);
                a[j] = add_q(a[j], t);
            }
            start += 2 * len;
        }
        len >>= 1;
    }
}

fn inv_ntt(a: &mut Poly) {
    let mut i = 127usize;
    let mut len = 2usize;
    while len <= 128 {
        let mut start = 0usize;
        while start < N {
            let zeta = ZETAS[i];
            i = i.saturating_sub(1);
            for j in start..start + len {
                let t = a[j];
                a[j] = add_q(t, a[j + len]);
                a[j + len] = mul_q(zeta, sub_q(a[j + len], t));
            }
            start += 2 * len;
        }
        len <<= 1;
    }
    for v in a.iter_mut() {
        *v = mul_q(*v, INV_128_MOD_Q as u16);
    }
}

fn multiply_ntts(f: &Poly, g: &Poly) -> Poly {
    let mut h = [0u16; N];
    for i in 0..128 {
        let a0 = f[2 * i];
        let a1 = f[2 * i + 1];
        let b0 = g[2 * i];
        let b1 = g[2 * i + 1];
        let gm = GAMMAS[i];
        let a0b0 = mul_q(a0, b0);
        let a1b1g = mul_q(mul_q(a1, b1), gm);
        h[2 * i] = add_q(a0b0, a1b1g);
        h[2 * i + 1] = add_q(mul_q(a0, b1), mul_q(a1, b0));
    }
    h
}

fn poly_add(a: &Poly, b: &Poly) -> Poly {
    let mut c = [0u16; N];
    for i in 0..N {
        c[i] = add_q(a[i], b[i]);
    }
    c
}

fn poly_sub(a: &Poly, b: &Poly) -> Poly {
    let mut c = [0u16; N];
    for i in 0..N {
        c[i] = sub_q(a[i], b[i]);
    }
    c
}

fn sample_ntt(rho: &[u8; 32], b1: u8, b2: u8) -> Poly {
    let mut sp = KeccakSponge::new(168);
    sp.absorb(rho);
    sp.absorb(&[b1, b2]);
    sp.finalize(0x1F);
    let mut out = [0u16; N];
    let mut j = 0usize;
    let mut buf = [0u8; 3];
    while j < N {
        sp.squeeze(&mut buf);
        let d1 = (buf[0] as u16) | (((buf[1] as u16) & 0x0F) << 8);
        let d2 = ((buf[1] as u16) >> 4) | ((buf[2] as u16) << 4);
        if (d1 as u32) < Q {
            out[j] = d1;
            j += 1;
        }
        if (d2 as u32) < Q && j < N {
            out[j] = d2;
            j += 1;
        }
    }
    out
}

fn sample_poly_cbd2(seed: &[u8; 32], nonce: u8) -> Poly {
    let mut sp = KeccakSponge::new(136);
    sp.absorb(seed);
    sp.absorb(&[nonce]);
    sp.finalize(0x1F);
    let mut bytes = [0u8; 128];
    sp.squeeze(&mut bytes);
    let mut out = [0u16; N];
    for i in 0..N {
        let bit_base = 4 * i;
        let b = bytes[bit_base / 8];
        let shift = bit_base % 8;
        let nib = (b >> shift) & 0x0F;
        let x = ((nib & 1) + ((nib >> 1) & 1)) as u16;
        let y = (((nib >> 2) & 1) + ((nib >> 3) & 1)) as u16;
        out[i] = sub_q(x, y);
    }
    out
}

#[inline]
fn compress_d(x: u16, d: u32) -> u16 {
    let num = ((x as u32) << d) + 1664;
    ((num / Q) & ((1u32 << d) - 1)) as u16
}

#[inline]
fn decompress_d(y: u16, d: u32) -> u16 {
    (((y as u32) * Q + (1u32 << (d - 1))) >> d) as u16
}

fn byte_encode(f: &Poly, d: usize, out: &mut Vec<u8>) {
    let byte_len = 32 * d;
    let start = out.len();
    out.resize(start + byte_len, 0u8);
    let dst = &mut out[start..start + byte_len];
    let mut bit_pos = 0usize;
    for &coeff in f.iter() {
        let mut v = coeff as u32;
        for _ in 0..d {
            if (v & 1) != 0 {
                dst[bit_pos >> 3] |= 1u8 << (bit_pos & 7);
            }
            v >>= 1;
            bit_pos += 1;
        }
    }
}

fn byte_decode(src: &[u8], d: usize) -> Poly {
    let mut out = [0u16; N];
    let mut bit_pos = 0usize;
    for coeff in out.iter_mut() {
        let mut v = 0u32;
        for b in 0..d {
            let bit = ((src[bit_pos >> 3] >> (bit_pos & 7)) & 1) as u32;
            v |= bit << b;
            bit_pos += 1;
        }
        *coeff = if d == 12 { (v % Q) as u16 } else { v as u16 };
    }
    out
}

fn hash_g(data: &[u8]) -> ([u8; 32], [u8; 32]) {
    let h = sha3_512(data);
    let mut a = [0u8; 32];
    let mut b = [0u8; 32];
    a.copy_from_slice(&h[..32]);
    b.copy_from_slice(&h[32..64]);
    (a, b)
}

fn kpke_keygen(d: &[u8; 32]) -> (Vec<u8>, Vec<u8>) {
    let mut g_in = [0u8; 33];
    g_in[..32].copy_from_slice(d);
    g_in[32] = K as u8;
    let (rho, sigma) = hash_g(&g_in);

    let mut a_hat = [[[0u16; N]; K]; K];
    for i in 0..K {
        for j in 0..K {
            a_hat[i][j] = sample_ntt(&rho, j as u8, i as u8);
        }
    }

    let mut nonce = 0u8;
    let mut s_hat = [[0u16; N]; K];
    for i in 0..K {
        s_hat[i] = sample_poly_cbd2(&sigma, nonce);
        ntt(&mut s_hat[i]);
        nonce += 1;
    }
    let mut e_hat = [[0u16; N]; K];
    for i in 0..K {
        e_hat[i] = sample_poly_cbd2(&sigma, nonce);
        ntt(&mut e_hat[i]);
        nonce += 1;
    }

    let mut t_hat = [[0u16; N]; K];
    for i in 0..K {
        let mut acc = e_hat[i];
        for j in 0..K {
            let prod = multiply_ntts(&a_hat[i][j], &s_hat[j]);
            acc = poly_add(&acc, &prod);
        }
        t_hat[i] = acc;
    }

    let mut ek_pke = Vec::with_capacity(MLKEM1024_EK_BYTES);
    for i in 0..K {
        byte_encode(&t_hat[i], 12, &mut ek_pke);
    }
    ek_pke.extend_from_slice(&rho);

    let mut dk_pke = Vec::with_capacity(384 * K);
    for i in 0..K {
        byte_encode(&s_hat[i], 12, &mut dk_pke);
    }
    (ek_pke, dk_pke)
}

fn kpke_encrypt(ek_pke: &[u8], m: &[u8; 32], r: &[u8; 32]) -> Vec<u8> {
    let mut t_hat = [[0u16; N]; K];
    for i in 0..K {
        t_hat[i] = byte_decode(&ek_pke[i * 384..(i + 1) * 384], 12);
    }
    let mut rho = [0u8; 32];
    rho.copy_from_slice(&ek_pke[384 * K..384 * K + 32]);

    let mut a_t = [[[0u16; N]; K]; K];
    for i in 0..K {
        for j in 0..K {
            a_t[i][j] = sample_ntt(&rho, i as u8, j as u8);
        }
    }

    let mut nonce = 0u8;
    let mut y_hat = [[0u16; N]; K];
    for i in 0..K {
        y_hat[i] = sample_poly_cbd2(r, nonce);
        ntt(&mut y_hat[i]);
        nonce += 1;
    }
    let mut e1 = [[0u16; N]; K];
    for i in 0..K {
        e1[i] = sample_poly_cbd2(r, nonce);
        nonce += 1;
    }
    let e2 = sample_poly_cbd2(r, nonce);

    let mut u = [[0u16; N]; K];
    for i in 0..K {
        let mut acc = [0u16; N];
        for j in 0..K {
            let prod = multiply_ntts(&a_t[i][j], &y_hat[j]);
            acc = poly_add(&acc, &prod);
        }
        inv_ntt(&mut acc);
        u[i] = poly_add(&acc, &e1[i]);
    }

    let m_poly = byte_decode(m, 1);
    let mut mu = [0u16; N];
    for i in 0..N {
        mu[i] = decompress_d(m_poly[i], 1);
    }

    let mut v = [0u16; N];
    for i in 0..K {
        let prod = multiply_ntts(&t_hat[i], &y_hat[i]);
        v = poly_add(&v, &prod);
    }
    inv_ntt(&mut v);
    v = poly_add(&v, &e2);
    v = poly_add(&v, &mu);

    let mut ct = Vec::with_capacity(MLKEM1024_CT_BYTES);
    for i in 0..K {
        let mut uc = [0u16; N];
        for j in 0..N {
            uc[j] = compress_d(u[i][j], 11);
        }
        byte_encode(&uc, 11, &mut ct);
    }
    let mut vc = [0u16; N];
    for j in 0..N {
        vc[j] = compress_d(v[j], 5);
    }
    byte_encode(&vc, 5, &mut ct);
    ct
}

fn kpke_decrypt(dk_pke: &[u8], ct: &[u8]) -> [u8; 32] {
    let mut u_hat = [[0u16; N]; K];
    for i in 0..K {
        let dec = byte_decode(&ct[i * 352..(i + 1) * 352], 11);
        for j in 0..N {
            u_hat[i][j] = decompress_d(dec[j], 11);
        }
        ntt(&mut u_hat[i]);
    }
    let v_dec = byte_decode(&ct[352 * K..352 * K + 160], 5);
    let mut v = [0u16; N];
    for j in 0..N {
        v[j] = decompress_d(v_dec[j], 5);
    }
    let mut s_hat = [[0u16; N]; K];
    for i in 0..K {
        s_hat[i] = byte_decode(&dk_pke[i * 384..(i + 1) * 384], 12);
    }
    let mut dot = [0u16; N];
    for i in 0..K {
        let prod = multiply_ntts(&s_hat[i], &u_hat[i]);
        dot = poly_add(&dot, &prod);
    }
    inv_ntt(&mut dot);
    let w = poly_sub(&v, &dot);
    let mut wc = [0u16; N];
    for j in 0..N {
        wc[j] = compress_d(w[j], 1);
    }
    let mut m_vec = Vec::with_capacity(32);
    byte_encode(&wc, 1, &mut m_vec);
    let mut m = [0u8; 32];
    m.copy_from_slice(&m_vec[..32]);
    m
}

pub fn mlkem1024_keygen_deterministic(d: &[u8; 32], z: &[u8; 32]) -> (Vec<u8>, Vec<u8>) {
    let (ek, dk_pke) = kpke_keygen(d);
    let h_ek = sha3_256(&ek);
    let mut dk = Vec::with_capacity(MLKEM1024_DK_BYTES);
    dk.extend_from_slice(&dk_pke);
    dk.extend_from_slice(&ek);
    dk.extend_from_slice(&h_ek);
    dk.extend_from_slice(z);
    (ek, dk)
}

pub fn mlkem1024_encaps_deterministic(ek: &[u8], m: &[u8; 32]) -> Result<([u8; 32], Vec<u8>), String> {
    if ek.len() != MLKEM1024_EK_BYTES {
        return Err(format!("invalid ML-KEM-1024 encapsulation key length: {}", ek.len()));
    }
    let h_ek = sha3_256(ek);
    let mut g_in = [0u8; 64];
    g_in[..32].copy_from_slice(m);
    g_in[32..64].copy_from_slice(&h_ek);
    let (ss, r) = hash_g(&g_in);
    let ct = kpke_encrypt(ek, m, &r);
    Ok((ss, ct))
}

pub fn mlkem1024_decaps(dk: &[u8], ct: &[u8]) -> Result<[u8; 32], String> {
    if dk.len() != MLKEM1024_DK_BYTES {
        return Err(format!("invalid ML-KEM-1024 decapsulation key length: {}", dk.len()));
    }
    if ct.len() != MLKEM1024_CT_BYTES {
        return Err(format!("invalid ML-KEM-1024 ciphertext length: {}", ct.len()));
    }
    let dk_pke = &dk[0..1536];
    let ek_pke = &dk[1536..3104];
    let h = &dk[3104..3136];
    let z = &dk[3136..3168];

    let m_prime = kpke_decrypt(dk_pke, ct);
    let mut g_in = [0u8; 64];
    g_in[..32].copy_from_slice(&m_prime);
    g_in[32..64].copy_from_slice(h);
    let (k_prime, r_prime) = hash_g(&g_in);

    let mut j_in = Vec::with_capacity(32 + ct.len());
    j_in.extend_from_slice(z);
    j_in.extend_from_slice(ct);
    let k_bar = shake256(&j_in, 32);

    let ct_prime = kpke_encrypt(ek_pke, &m_prime, &r_prime);
    let mut diff = 0u8;
    for i in 0..MLKEM1024_CT_BYTES {
        diff |= ct[i] ^ ct_prime[i];
    }
    let mask = ((diff as u16).wrapping_sub(1) >> 8) as u8;
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = (k_prime[i] & mask) | (k_bar[i] & !mask);
    }
    Ok(out)
}

pub fn pq_fingerprint(ek: &[u8]) -> String {
    let h = sha3_256(ek);
    let mut s = String::with_capacity(24);
    for &b in &h[..12] {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    format!("mlkem1024:{s}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(bytes: &[u8]) -> String {
        let mut s = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            use std::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }

    #[test]
    fn fips202_kat_vectors() {
        assert_eq!(
            hex(&sha3_256(b"")),
            "a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a"
        );
        assert_eq!(
            hex(&sha3_256(b"abc")),
            "3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532"
        );
        assert_eq!(
            hex(&sha3_512(b"abc")),
            "b751850b1a57168a5693cd924b6b096e08f621827444f70d884f5d0240d2712e10e116e9192af3c91a7ec57647e3934057340b4cf408d5a56592f8274eec53f0"
        );
        assert_eq!(
            hex(&shake128(b"abc", 32)),
            "5881092dd818bf5cf8a3ddb793fbcba74097d5c526a6d35f97b83351940f2cc8"
        );
        assert_eq!(
            hex(&shake256(b"abc", 32)),
            "483366601360a8771c6863080cc4114d8db44530f8f1e1ee4f94ea37e78b5739"
        );
    }

    #[test]
    fn mlkem1024_roundtrip_and_implicit_rejection() {
        let d = [0x42u8; 32];
        let z = [0x99u8; 32];
        let m = [0xA5u8; 32];
        let (ek, dk) = mlkem1024_keygen_deterministic(&d, &z);
        assert_eq!(ek.len(), MLKEM1024_EK_BYTES);
        assert_eq!(dk.len(), MLKEM1024_DK_BYTES);
        let (ss_enc, ct) = mlkem1024_encaps_deterministic(&ek, &m).unwrap();
        assert_eq!(ct.len(), MLKEM1024_CT_BYTES);
        let ss_dec = mlkem1024_decaps(&dk, &ct).unwrap();
        assert_eq!(ss_enc, ss_dec);

        let mut bad_ct = ct.clone();
        bad_ct[77] ^= 0x01;
        let ss_bad = mlkem1024_decaps(&dk, &bad_ct).unwrap();
        assert_ne!(ss_bad, ss_enc);
        let mut expected_in = Vec::with_capacity(32 + bad_ct.len());
        expected_in.extend_from_slice(&z);
        expected_in.extend_from_slice(&bad_ct);
        let expected_rej = shake256(&expected_in, 32);
        assert_eq!(&ss_bad[..], &expected_rej[..]);
    }
}
