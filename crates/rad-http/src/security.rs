use crate::pqc::{
    hkdf_sha3_256, hmac_sha3_256, mlkem1024_decaps, mlkem1024_encaps_deterministic,
    mlkem1024_keygen_deterministic, pbkdf2_hmac_sha3_512, pq_fingerprint, MLKEM1024_DK_BYTES,
    MLKEM1024_EK_BYTES,
};
use axum::http::HeaderMap;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

const SESSION_TTL_SECS: u64 = 86_400;
const PBKDF2_SHA3_ITERS: u32 = 100_000;
const MAX_LOGIN_FAILS: u32 = 5;
const LOCKOUT_SECS: u64 = 30;

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = Vec::with_capacity(((data.len() + 9 + 63) / 64) * 64);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    let mut w = [0u32; 64];
    for chunk in msg.chunks_exact(64) {
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 32];
    for (i, v) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&v.to_be_bytes());
    }
    out
}

fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut k_block = [0u8; 64];
    if key.len() > 64 {
        let kh = sha256(key);
        k_block[..32].copy_from_slice(&kh);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k_block[i];
        opad[i] ^= k_block[i];
    }
    let mut inner = Vec::with_capacity(64 + msg.len());
    inner.extend_from_slice(&ipad);
    inner.extend_from_slice(msg);
    let ih = sha256(&inner);
    let mut outer = Vec::with_capacity(64 + 32);
    outer.extend_from_slice(&opad);
    outer.extend_from_slice(&ih);
    sha256(&outer)
}

fn pbkdf2_hmac_sha256(password: &[u8], salt: &[u8], iters: u32) -> [u8; 32] {
    let mut sb = Vec::with_capacity(salt.len() + 4);
    sb.extend_from_slice(salt);
    sb.extend_from_slice(&1u32.to_be_bytes());
    let mut u = hmac_sha256(password, &sb);
    let mut res = u;
    for _ in 1..iters {
        u = hmac_sha256(password, &u);
        for i in 0..32 {
            res[i] ^= u[i];
        }
    }
    res
}

pub fn to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub fn from_hex(s: &str) -> Option<Vec<u8>> {
    if (s.len() & 1) != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let b = s.as_bytes();
    for i in (0..b.len()).step_by(2) {
        let hi = (b[i] as char).to_digit(16)? as u8;
        let lo = (b[i + 1] as char).to_digit(16)? as u8;
        out.push((hi << 4) | lo);
    }
    Some(out)
}

static RNG_COUNTER: AtomicU64 = AtomicU64::new(1);

pub fn random_bytes(len: usize) -> Vec<u8> {
    #[cfg(unix)]
    {
        use std::io::Read;
        if let Ok(mut f) = fs::File::open("/dev/urandom") {
            let mut buf = vec![0u8; len];
            if f.read_exact(&mut buf).is_ok() {
                return buf;
            }
        }
    }
    let mut out = Vec::with_capacity(len);
    let pid = std::process::id() as u64;
    let stack_ptr = (&out as *const Vec<u8>) as usize as u64;
    while out.len() < len {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let c = RNG_COUNTER.fetch_add(1, Ordering::Relaxed);
        let mut seed = Vec::with_capacity(40);
        seed.extend_from_slice(&nanos.to_le_bytes());
        seed.extend_from_slice(&pid.to_le_bytes());
        seed.extend_from_slice(&stack_ptr.to_le_bytes());
        seed.extend_from_slice(&c.to_le_bytes());
        let h = sha256(&seed);
        let need = (len - out.len()).min(32);
        out.extend_from_slice(&h[..need]);
    }
    out
}

pub fn hash_password(password: &str) -> String {
    let salt = random_bytes(32);
    let dk = pbkdf2_hmac_sha3_512(password.as_bytes(), &salt, PBKDF2_SHA3_ITERS);
    format!("pbkdf2_sha3_512${PBKDF2_SHA3_ITERS}${}${}", to_hex(&salt), to_hex(&dk))
}

pub fn verify_password(password: &str, stored: &str) -> bool {
    let parts: Vec<&str> = stored.split('$').collect();
    if parts.len() != 4 {
        return false;
    }
    let Ok(iters) = parts[1].parse::<u32>() else {
        return false;
    };
    let Some(salt) = from_hex(parts[2]) else {
        return false;
    };
    let Some(expected) = from_hex(parts[3]) else {
        return false;
    };
    if iters == 0 || iters > 500_000 {
        return false;
    }
    match parts[0] {
        "pbkdf2_sha3_512" => {
            if expected.len() != 64 {
                return false;
            }
            let dk = pbkdf2_hmac_sha3_512(password.as_bytes(), &salt, iters);
            ct_eq(&dk, &expected)
        }
        "pbkdf2_sha256" => {
            if expected.len() != 32 {
                return false;
            }
            let dk = pbkdf2_hmac_sha256(password.as_bytes(), &salt, iters);
            ct_eq(&dk, &expected)
        }
        _ => false,
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ApiKeyEntry {
    pub id: String,
    pub label: String,
    pub key: String,
    pub created_unix: u64,
    pub enabled: bool,
    #[serde(default)]
    pub source: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct ApiKeyPublic {
    pub id: String,
    pub label: String,
    pub masked: String,
    pub key: String,
    pub created_unix: u64,
    pub enabled: bool,
    pub source: String,
}

fn mask_key(k: &str) -> String {
    let chars: Vec<char> = k.chars().collect();
    if chars.len() <= 10 {
        return "*".repeat(chars.len());
    }
    let head: String = chars[..6].iter().collect();
    let tail: String = chars[chars.len() - 4..].iter().collect();
    format!("{head}••••{tail}")
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct PersistedSecurity {
    require_api_key: bool,
    ui_password_hash: Option<String>,
    api_keys: Vec<ApiKeyEntry>,
    #[serde(default)]
    pqc_ek_hex: Option<String>,
    #[serde(default)]
    pqc_dk_hex: Option<String>,
}

#[derive(Default)]
struct RateLimitState {
    fails: u32,
    locked_until: u64,
}

struct SecurityInner {
    require_api_key: bool,
    ui_password_hash: Option<String>,
    api_keys: Vec<ApiKeyEntry>,
    sessions: HashMap<String, u64>,
    pqc_ek: Vec<u8>,
    pqc_dk: Vec<u8>,
}

pub struct SecurityManager {
    ui_no_auth_flag: bool,
    store_path: Option<PathBuf>,
    inner: RwLock<SecurityInner>,
    rate_limit: Mutex<RateLimitState>,
}

impl SecurityManager {
    pub fn default_store_path(port: u16) -> Option<PathBuf> {
        let home = std::env::var("HOME")
            .or_else(|_| std::env::var("USERPROFILE"))
            .ok()?;
        let dir = PathBuf::from(home).join(".rad");
        Some(dir.join(format!("security_{port}.json")))
    }

    pub fn load_or_init(
        cli_keys: Vec<String>,
        ui_no_auth_flag: bool,
        store_path: Option<PathBuf>,
    ) -> Self {
        let persisted = store_path
            .as_ref()
            .and_then(|p| fs::read_to_string(p).ok())
            .and_then(|s| serde_json::from_str::<PersistedSecurity>(&s).ok());
        let mut api_keys: Vec<ApiKeyEntry> = Vec::new();
        let mut pqc_pair: Option<(Vec<u8>, Vec<u8>)> = None;
        let (require_api_key, ui_password_hash) = if let Some(ps) = persisted {
            api_keys = ps.api_keys;
            if let (Some(ek_h), Some(dk_h)) = (ps.pqc_ek_hex.as_deref(), ps.pqc_dk_hex.as_deref()) {
                if let (Some(ek), Some(dk)) = (from_hex(ek_h), from_hex(dk_h)) {
                    if ek.len() == MLKEM1024_EK_BYTES && dk.len() == MLKEM1024_DK_BYTES {
                        pqc_pair = Some((ek, dk));
                    }
                }
            }
            for (idx, ck) in cli_keys.iter().enumerate() {
                if !ck.trim().is_empty() && !api_keys.iter().any(|e| ct_eq(e.key.as_bytes(), ck.trim().as_bytes())) {
                    api_keys.push(ApiKeyEntry {
                        id: format!("cli-{}", idx + 1),
                        label: format!("CLI key {}", idx + 1),
                        key: ck.trim().to_string(),
                        created_unix: now_unix(),
                        enabled: true,
                        source: "cli".to_string(),
                    });
                }
            }
            (ps.require_api_key, ps.ui_password_hash)
        } else {
            for (idx, ck) in cli_keys.iter().enumerate() {
                if !ck.trim().is_empty() {
                    api_keys.push(ApiKeyEntry {
                        id: format!("cli-{}", idx + 1),
                        label: format!("CLI key {}", idx + 1),
                        key: ck.trim().to_string(),
                        created_unix: now_unix(),
                        enabled: true,
                        source: "cli".to_string(),
                    });
                }
            }
            (!api_keys.is_empty(), None)
        };
        let generated_pqc = pqc_pair.is_none();
        let (pqc_ek, pqc_dk) = pqc_pair.unwrap_or_else(|| {
            let d_v = random_bytes(32);
            let z_v = random_bytes(32);
            let mut d = [0u8; 32];
            let mut z = [0u8; 32];
            d.copy_from_slice(&d_v);
            z.copy_from_slice(&z_v);
            mlkem1024_keygen_deterministic(&d, &z)
        });
        let mgr = Self {
            ui_no_auth_flag,
            store_path,
            inner: RwLock::new(SecurityInner {
                require_api_key,
                ui_password_hash,
                api_keys,
                sessions: HashMap::new(),
                pqc_ek,
                pqc_dk,
            }),
            rate_limit: Mutex::new(RateLimitState::default()),
        };
        if generated_pqc {
            if let Ok(g) = mgr.inner.read() {
                mgr.save_locked(&g);
            }
        }
        mgr
    }

    fn save_locked(&self, inner: &SecurityInner) {
        let Some(ref path) = self.store_path else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let payload = PersistedSecurity {
            require_api_key: inner.require_api_key,
            ui_password_hash: inner.ui_password_hash.clone(),
            api_keys: inner.api_keys.clone(),
            pqc_ek_hex: Some(to_hex(&inner.pqc_ek)),
            pqc_dk_hex: Some(to_hex(&inner.pqc_dk)),
        };
        if let Ok(json_s) = serde_json::to_string_pretty(&payload) {
            let tmp = path.with_extension("json.tmp");
            if fs::write(&tmp, json_s).is_ok() {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600));
                }
                let _ = fs::rename(&tmp, path);
            }
        }
    }

    pub fn first_active_key(&self) -> Option<String> {
        let g = self.inner.read().ok()?;
        g.api_keys.iter().find(|k| k.enabled).map(|k| k.key.clone())
    }

    pub fn has_ui_password(&self) -> bool {
        self.inner
            .read()
            .map(|g| g.ui_password_hash.is_some())
            .unwrap_or(false)
    }

    pub fn require_api_key(&self) -> bool {
        self.inner
            .read()
            .map(|g| g.require_api_key)
            .unwrap_or(false)
    }

    pub fn ui_auth_required(&self) -> bool {
        let Ok(g) = self.inner.read() else {
            return false;
        };
        if g.ui_password_hash.is_some() {
            return true;
        }
        if self.ui_no_auth_flag {
            return false;
        }
        g.require_api_key && g.api_keys.iter().any(|k| k.enabled)
    }

    fn extract_session_token(headers: &HeaderMap, query_key: Option<&str>) -> Option<String> {
        if let Some(v) = headers.get("x-rad-session").and_then(|v| v.to_str().ok()) {
            let t = v.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
        if let Some(cookie_hdr) = headers.get("cookie").and_then(|v| v.to_str().ok()) {
            for part in cookie_hdr.split(';') {
                let p = part.trim();
                if let Some(val) = p.strip_prefix("rad_session=") {
                    let t = val.trim();
                    if !t.is_empty() {
                        return Some(t.to_string());
                    }
                }
            }
        }
        if let Some(auth) = headers.get("authorization").and_then(|v| v.to_str().ok()) {
            if let Some(tok) = auth.strip_prefix("Bearer ").or_else(|| auth.strip_prefix("bearer ")) {
                let t = tok.trim();
                if t.starts_with("rad_pqsess_") || t.starts_with("rad_sess_") {
                    return Some(t.to_string());
                }
            }
        }
        if let Some(q) = query_key {
            let t = q.trim();
            if t.starts_with("rad_pqsess_") || t.starts_with("rad_sess_") {
                return Some(t.to_string());
            }
        }
        None
    }

    fn extract_api_key(headers: &HeaderMap, query_key: Option<&str>) -> Option<String> {
        if let Some(auth) = headers.get("authorization").and_then(|v| v.to_str().ok()) {
            if let Some(tok) = auth.strip_prefix("Bearer ").or_else(|| auth.strip_prefix("bearer ")) {
                let t = tok.trim();
                if !t.is_empty() {
                    return Some(t.to_string());
                }
            }
        }
        if let Some(k) = headers.get("x-api-key").and_then(|v| v.to_str().ok()) {
            let t = k.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
        if let Some(q) = query_key {
            let t = q.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
        None
    }

    pub fn check_api_headers(&self, headers: &HeaderMap) -> bool {
        let Ok(g) = self.inner.read() else {
            return false;
        };
        if !g.require_api_key {
            return true;
        }
        let Some(provided) = Self::extract_api_key(headers, None) else {
            return false;
        };
        if provided.starts_with("rad_sess_") {
            let now = now_unix();
            return g.sessions.get(&provided).map(|&exp| exp > now).unwrap_or(false);
        }
        g.api_keys
            .iter()
            .any(|k| k.enabled && ct_eq(provided.as_bytes(), k.key.as_bytes()))
    }

    pub fn check_api_key_str(&self, provided: Option<&str>) -> bool {
        let Ok(g) = self.inner.read() else {
            return false;
        };
        if !g.require_api_key {
            return true;
        }
        let Some(tok) = provided.map(|s| s.trim()).filter(|s| !s.is_empty()) else {
            return false;
        };
        if tok.starts_with("rad_pqsess_") || tok.starts_with("rad_sess_") {
            let now = now_unix();
            return g.sessions.get(tok).map(|&exp| exp > now).unwrap_or(false);
        }
        g.api_keys
            .iter()
            .any(|k| k.enabled && ct_eq(tok.as_bytes(), k.key.as_bytes()))
    }

    pub fn check_ui_access(&self, headers: &HeaderMap, query_key: Option<&str>) -> bool {
        let Ok(g) = self.inner.read() else {
            return false;
        };
        let now = now_unix();
        if g.ui_password_hash.is_some() {
            if let Some(st) = Self::extract_session_token(headers, query_key) {
                return g.sessions.get(&st).map(|&exp| exp > now).unwrap_or(false);
            }
            return false;
        }
        if self.ui_no_auth_flag {
            return true;
        }
        if !g.require_api_key || !g.api_keys.iter().any(|k| k.enabled) {
            return true;
        }
        if let Some(st) = Self::extract_session_token(headers, query_key) {
            if g.sessions.get(&st).map(|&exp| exp > now).unwrap_or(false) {
                return true;
            }
        }
        if let Some(k) = Self::extract_api_key(headers, query_key) {
            return g
                .api_keys
                .iter()
                .any(|e| e.enabled && ct_eq(k.as_bytes(), e.key.as_bytes()));
        }
        false
    }

    pub fn login(&self, secret: &str) -> Result<String, String> {
        let now = now_unix();
        if let Ok(rl) = self.rate_limit.lock() {
            if rl.locked_until > now {
                let wait = rl.locked_until - now;
                return Err(format!("too many failed attempts; retry in {wait}s"));
            }
        }
        let ok = {
            let Ok(g) = self.inner.read() else {
                return Err("security state lock error".to_string());
            };
            if let Some(ref ph) = g.ui_password_hash {
                verify_password(secret, ph)
            } else if g.require_api_key && g.api_keys.iter().any(|k| k.enabled) {
                g.api_keys
                    .iter()
                    .any(|k| k.enabled && ct_eq(secret.trim().as_bytes(), k.key.as_bytes()))
            } else {
                true
            }
        };
        if !ok {
            if let Ok(mut rl) = self.rate_limit.lock() {
                rl.fails += 1;
                if rl.fails >= MAX_LOGIN_FAILS {
                    rl.locked_until = now + LOCKOUT_SECS;
                    rl.fails = 0;
                }
            }
            return Err("invalid credentials".to_string());
        }
        if let Ok(mut rl) = self.rate_limit.lock() {
            rl.fails = 0;
            rl.locked_until = 0;
        }
        let tok = format!("rad_pqsess_{}", to_hex(&random_bytes(32)));
        if let Ok(mut g) = self.inner.write() {
            if let Some(ref ph) = g.ui_password_hash {
                if ph.starts_with("pbkdf2_sha256$") {
                    g.ui_password_hash = Some(hash_password(secret));
                    self.save_locked(&g);
                }
            }
            g.sessions.retain(|_, &mut exp| exp > now);
            g.sessions.insert(tok.clone(), now + SESSION_TTL_SECS);
        }
        Ok(tok)
    }

    pub fn logout(&self, headers: &HeaderMap) {
        if let Some(tok) = Self::extract_session_token(headers, None) {
            if let Ok(mut g) = self.inner.write() {
                g.sessions.remove(&tok);
            }
        }
    }

    pub fn set_ui_password(&self, current: Option<&str>, new_password: &str) -> Result<String, String> {
        let trimmed = new_password.trim();
        if trimmed.len() < 4 {
            return Err("password must be at least 4 characters".to_string());
        }
        let hashed = hash_password(trimmed);
        let tok = format!("rad_pqsess_{}", to_hex(&random_bytes(32)));
        let now = now_unix();
        let mut g = self.inner.write().map_err(|_| "lock error".to_string())?;
        if let Some(ref existing) = g.ui_password_hash {
            let cur = current.unwrap_or("");
            if !verify_password(cur, existing) {
                return Err("current password is incorrect".to_string());
            }
        }
        g.ui_password_hash = Some(hashed);
        g.sessions.clear();
        g.sessions.insert(tok.clone(), now + SESSION_TTL_SECS);
        self.save_locked(&g);
        Ok(tok)
    }

    pub fn clear_ui_password(&self, current: &str) -> Result<(), String> {
        let mut g = self.inner.write().map_err(|_| "lock error".to_string())?;
        if let Some(ref existing) = g.ui_password_hash {
            if !verify_password(current, existing) {
                return Err("current password is incorrect".to_string());
            }
        }
        g.ui_password_hash = None;
        g.sessions.clear();
        self.save_locked(&g);
        Ok(())
    }

    pub fn set_require_api_key(&self, require: bool) -> bool {
        if let Ok(mut g) = self.inner.write() {
            g.require_api_key = require;
            self.save_locked(&g);
            return g.require_api_key;
        }
        require
    }

    pub fn create_key(&self, label: &str, custom_key: Option<&str>) -> Result<ApiKeyPublic, String> {
        let lbl = if label.trim().is_empty() {
            "API Key".to_string()
        } else {
            label.trim().chars().take(64).collect()
        };
        let key_val = match custom_key.map(|s| s.trim()).filter(|s| !s.is_empty()) {
            Some(c) => {
                if c.len() < 8 {
                    return Err("custom API key must be at least 8 characters".to_string());
                }
                c.to_string()
            }
            None => format!("rad_pqsk_{}", to_hex(&random_bytes(32))),
        };
        let id = format!("key-{}", to_hex(&random_bytes(6)));
        let entry = ApiKeyEntry {
            id: id.clone(),
            label: lbl,
            key: key_val,
            created_unix: now_unix(),
            enabled: true,
            source: "ui".to_string(),
        };
        let mut g = self.inner.write().map_err(|_| "lock error".to_string())?;
        if g.api_keys.iter().any(|k| ct_eq(k.key.as_bytes(), entry.key.as_bytes())) {
            return Err("an identical API key already exists".to_string());
        }
        g.api_keys.push(entry.clone());
        self.save_locked(&g);
        Ok(ApiKeyPublic {
            id: entry.id,
            label: entry.label,
            masked: mask_key(&entry.key),
            key: entry.key,
            created_unix: entry.created_unix,
            enabled: entry.enabled,
            source: entry.source,
        })
    }

    pub fn toggle_key(&self, id: &str, enabled: bool) -> Result<(), String> {
        let mut g = self.inner.write().map_err(|_| "lock error".to_string())?;
        let Some(k) = g.api_keys.iter_mut().find(|k| k.id == id) else {
            return Err("API key not found".to_string());
        };
        k.enabled = enabled;
        self.save_locked(&g);
        Ok(())
    }

    pub fn revoke_key(&self, id: &str) -> Result<(), String> {
        let mut g = self.inner.write().map_err(|_| "lock error".to_string())?;
        let before = g.api_keys.len();
        g.api_keys.retain(|k| k.id != id);
        if g.api_keys.len() == before {
            return Err("API key not found".to_string());
        }
        self.save_locked(&g);
        Ok(())
    }

    pub fn pqc_fingerprint(&self) -> String {
        self.inner
            .read()
            .map(|g| pq_fingerprint(&g.pqc_ek))
            .unwrap_or_else(|_| "mlkem1024:unknown".to_string())
    }

    pub fn pqc_info_json(&self) -> serde_json::Value {
        let Ok(g) = self.inner.read() else {
            return serde_json::json!({});
        };
        serde_json::json!({
            "suite": "NIST FIPS 203 ML-KEM-1024 + FIPS 202 SHA3-512",
            "kem": "ML-KEM-1024",
            "kdf": "PBKDF2-HMAC-SHA3-512 (100k)",
            "hash": "SHA3-512 / SHAKE256",
            "security_level": "NIST Level 5 (256-bit PQ)",
            "key_bits": 256,
            "ek_bytes": g.pqc_ek.len(),
            "fingerprint": pq_fingerprint(&g.pqc_ek),
            "ek_hex": to_hex(&g.pqc_ek),
        })
    }

    pub fn pqc_decapsulate(&self, ciphertext_hex: &str, client_nonce: &str) -> Result<serde_json::Value, String> {
        let ct = from_hex(ciphertext_hex.trim()).ok_or_else(|| "invalid hex ciphertext".to_string())?;
        let (ss, fp) = {
            let g = self.inner.read().map_err(|_| "lock error".to_string())?;
            let ss = mlkem1024_decaps(&g.pqc_dk, &ct)?;
            (ss, pq_fingerprint(&g.pqc_ek))
        };
        let derived = hkdf_sha3_256(&ss, client_nonce.as_bytes(), b"rad-mlkem1024-handshake-v1");
        let proof = hmac_sha3_256(&derived, b"rad-pqc-verified");
        Ok(serde_json::json!({
            "ok": true,
            "kem": "ML-KEM-1024",
            "fingerprint": fp,
            "proof_sha3": to_hex(&proof),
        }))
    }

    pub fn pqc_self_test(&self) -> Result<serde_json::Value, String> {
        let t0 = std::time::Instant::now();
        let (ek, dk, fp) = {
            let g = self.inner.read().map_err(|_| "lock error".to_string())?;
            (g.pqc_ek.clone(), g.pqc_dk.clone(), pq_fingerprint(&g.pqc_ek))
        };
        let m_v = random_bytes(32);
        let mut m = [0u8; 32];
        m.copy_from_slice(&m_v);
        let (ss_enc, ct) = mlkem1024_encaps_deterministic(&ek, &m)?;
        let ss_dec = mlkem1024_decaps(&dk, &ct)?;
        if !ct_eq(&ss_enc, &ss_dec) {
            return Err("ML-KEM-1024 shared secret mismatch".to_string());
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let session_hash = hmac_sha3_256(&ss_dec, b"rad-self-test");
        Ok(serde_json::json!({
            "ok": true,
            "kem": "ML-KEM-1024 (FIPS 203)",
            "fingerprint": fp,
            "ek_bytes": ek.len(),
            "ct_bytes": ct.len(),
            "shared_secret_bits": 256,
            "elapsed_ms": elapsed_ms,
            "verify_tag": to_hex(&session_hash[..8]),
        }))
    }

    pub fn snapshot_json(&self) -> serde_json::Value {
        let Ok(g) = self.inner.read() else {
            return serde_json::json!({});
        };
        let keys: Vec<ApiKeyPublic> = g
            .api_keys
            .iter()
            .map(|e| ApiKeyPublic {
                id: e.id.clone(),
                label: e.label.clone(),
                masked: mask_key(&e.key),
                key: e.key.clone(),
                created_unix: e.created_unix,
                enabled: e.enabled,
                source: e.source.clone(),
            })
            .collect();
        let active_sessions = {
            let now = now_unix();
            g.sessions.values().filter(|&&exp| exp > now).count()
        };
        serde_json::json!({
            "require_api_key": g.require_api_key,
            "open_endpoint": !g.require_api_key,
            "ui_password_set": g.ui_password_hash.is_some(),
            "ui_auth_required": self.ui_auth_required(),
            "ui_no_auth_flag": self.ui_no_auth_flag,
            "active_sessions": active_sessions,
            "store_path": self.store_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
            "pqc": {
                "suite": "ML-KEM-1024 + SHA3-512",
                "kem": "ML-KEM-1024 (FIPS 203)",
                "kdf": "PBKDF2-HMAC-SHA3-512 (100k)",
                "hash": "SHA3-512 / SHAKE256",
                "security_level": "NIST Level 5 (256-bit PQ)",
                "key_bits": 256,
                "fingerprint": pq_fingerprint(&g.pqc_ek),
            },
            "keys": keys,
        })
    }

    pub fn store_path(&self) -> Option<&Path> {
        self.store_path.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    #[test]
    fn password_pbkdf2_and_session_lifecycle() {
        let tmp = std::env::temp_dir().join(format!("rad_sec_test_{}.json", std::process::id()));
        let _ = fs::remove_file(&tmp);
        let mgr = SecurityManager::load_or_init(vec![], true, Some(tmp.clone()));
        assert!(!mgr.require_api_key());
        assert!(!mgr.ui_auth_required());

        let tok = mgr.set_ui_password(None, "supersecret123").unwrap();
        assert!(mgr.has_ui_password());
        assert!(mgr.ui_auth_required());

        let mut hdrs = HeaderMap::new();
        assert!(!mgr.check_ui_access(&hdrs, None));
        hdrs.insert("x-rad-session", HeaderValue::from_str(&tok).unwrap());
        assert!(mgr.check_ui_access(&hdrs, None));

        assert!(mgr.login("wrongpass").is_err());
        let tok2 = mgr.login("supersecret123").unwrap();
        assert!(tok2.starts_with("rad_pqsess_"));

        let created = mgr.create_key("Cybara", None).unwrap();
        assert!(created.key.starts_with("rad_pqsk_"));
        mgr.set_require_api_key(true);
        let mut api_h = HeaderMap::new();
        assert!(!mgr.check_api_headers(&api_h));
        api_h.insert(
            "authorization",
            HeaderValue::from_str(&format!("Bearer {}", created.key)).unwrap(),
        );
        assert!(mgr.check_api_headers(&api_h));

        mgr.toggle_key(&created.id, false).unwrap();
        assert!(!mgr.check_api_headers(&api_h));
        mgr.toggle_key(&created.id, true).unwrap();
        assert!(mgr.check_api_headers(&api_h));

        let fp_before = mgr.pqc_fingerprint();
        let st = mgr.pqc_self_test().unwrap();
        assert_eq!(st["ok"], serde_json::json!(true));

        let reloaded = SecurityManager::load_or_init(vec![], true, Some(tmp.clone()));
        assert_eq!(reloaded.pqc_fingerprint(), fp_before);
        assert!(reloaded.has_ui_password());
        assert!(reloaded.require_api_key());
        assert!(reloaded.check_api_headers(&api_h));

        reloaded.clear_ui_password("supersecret123").unwrap();
        assert!(!reloaded.has_ui_password());
        assert!(!reloaded.ui_auth_required());
        let _ = fs::remove_file(&tmp);
    }
}
