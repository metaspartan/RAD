use crate::pqc::{hkdf_sha3_256, hmac_sha3_256, mlkem1024_encaps_deterministic, pq_fingerprint, MLKEM1024_EK_BYTES};
use crate::security::{ct_eq, from_hex, random_bytes, to_hex};
use axum::body::Body;
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpStream, UdpSocket};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const FLEET_UDP_PORT: u16 = 3349;
const FLEET_MCAST_ADDR: Ipv4Addr = Ipv4Addr::new(239, 255, 77, 42);
const PEER_STALE_SECS: u64 = 20;
const BEACON_REPLAY_WINDOW_SECS: u64 = 45;

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn is_private_lan_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            let o = v4.octets();
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || (o[0] == 100 && (o[1] & 0xC0) == 64)
        }
        IpAddr::V6(v6) => {
            v6.is_loopback()
                || (v6.segments()[0] & 0xfe00) == 0xfc00
                || (v6.segments()[0] & 0xffc0) == 0xfe80
        }
    }
}

pub fn parse_http_host_port(url: &str) -> Option<(String, u16, String)> {
    let trimmed = url.trim().trim_end_matches('/');
    let rest = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
        .unwrap_or(trimmed);
    let (host_port, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], rest[idx..].to_string()),
        None => (rest, String::new()),
    };
    if host_port.is_empty() {
        return None;
    }
    if let Some((h, p)) = host_port.rsplit_once(':') {
        let port = p.parse::<u16>().ok()?;
        Some((h.to_string(), port, path))
    } else {
        Some((host_port.to_string(), 80, path))
    }
}

fn validate_lan_host(host: &str, allow_private_only: bool) -> Result<String, String> {
    if !allow_private_only {
        return Ok(host.to_string());
    }
    if host.eq_ignore_ascii_case("localhost") {
        return Ok("127.0.0.1".to_string());
    }
    if let Ok(ip) = host.parse::<IpAddr>() {
        if is_private_lan_ip(ip) {
            return Ok(ip.to_string());
        }
        return Err(format!("peer IP {ip} is outside private LAN / RFC1918 ranges"));
    }
    use std::net::ToSocketAddrs;
    let addrs: Vec<SocketAddr> = (host, 80)
        .to_socket_addrs()
        .map_err(|e| format!("cannot resolve host {host}: {e}"))?
        .collect();
    if addrs.is_empty() {
        return Err(format!("no addresses resolved for {host}"));
    }
    if addrs.iter().all(|a| is_private_lan_ip(a.ip())) {
        Ok(addrs[0].ip().to_string())
    } else {
        Err(format!("host {host} resolves outside private LAN ranges"))
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LocalNodeInfo {
    pub node_id: String,
    pub name: String,
    pub host: String,
    pub api_port: u16,
    pub ui_port: u16,
    pub backend: String,
    pub gpu_count: usize,
    pub gpu_summary: String,
    pub vram_used_bytes: u64,
    pub vram_total_bytes: u64,
    pub models: Vec<String>,
    pub active_reqs: u64,
    pub decode_tps: f64,
    pub prefill_tps: f64,
    pub pqc_fingerprint: String,
    pub open_endpoint: bool,
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub git_commit: String,
    #[serde(default)]
    pub link_speed_mbps: u32,
    #[serde(default)]
    pub link_label: String,
}

fn default_peer_routing() -> bool {
    true
}

fn default_peer_priority() -> u8 {
    50
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ManualPeerConfig {
    pub id: String,
    pub name: String,
    pub api_url: String,
    pub ui_url: Option<String>,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default = "default_peer_routing")]
    pub routing_enabled: bool,
    #[serde(default = "default_peer_priority")]
    pub priority: u8,
    #[serde(default)]
    pub tags: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FleetPeer {
    pub id: String,
    pub name: String,
    pub host: String,
    pub api_port: u16,
    pub ui_port: Option<u16>,
    pub api_url: String,
    pub ui_url: Option<String>,
    pub source: String,
    pub status: String,
    pub backend: String,
    pub gpu_count: usize,
    pub gpu_summary: String,
    pub vram_used_bytes: u64,
    pub vram_total_bytes: u64,
    pub models: Vec<String>,
    pub active_reqs: u64,
    pub decode_tps: f64,
    pub prefill_tps: f64,
    pub latency_ms: f64,
    pub pqc_fingerprint: String,
    pub pqc_verified: bool,
    pub open_endpoint: bool,
    pub last_seen_unix: u64,
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub git_commit: String,
    #[serde(default)]
    pub link_speed_mbps: u32,
    #[serde(default)]
    pub link_label: String,
    #[serde(default)]
    pub measured_mbps: f64,
    #[serde(default = "default_peer_routing")]
    pub routing_enabled: bool,
    #[serde(default = "default_peer_priority")]
    pub priority: u8,
    #[serde(default)]
    pub tags: String,
    #[serde(skip_serializing)]
    pub api_key: Option<String>,
}

fn default_routing_strategy() -> String {
    "lowest-load".to_string()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct PersistedFleet {
    discovery_enabled: bool,
    routing_enabled: bool,
    require_fleet_secret: bool,
    allow_private_lan_only: bool,
    #[serde(default = "default_routing_strategy")]
    routing_strategy: String,
    fleet_secret: Option<String>,
    manual_peers: Vec<ManualPeerConfig>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct BeaconPacket {
    proto: String,
    node_id: String,
    name: String,
    api_port: u16,
    ui_port: u16,
    backend: String,
    gpu_count: usize,
    gpu_summary: String,
    vram_used_bytes: u64,
    vram_total_bytes: u64,
    models: Vec<String>,
    active_reqs: u64,
    decode_tps: f64,
    prefill_tps: f64,
    pqc_fingerprint: String,
    open_endpoint: bool,
    ts_unix: u64,
    #[serde(default)]
    version: String,
    #[serde(default)]
    git_commit: String,
    #[serde(default)]
    link_speed_mbps: u32,
    #[serde(default)]
    link_label: String,
    #[serde(default)]
    auth_tag: String,
}

impl BeaconPacket {
    fn canonical_payload(&self) -> String {
        format!(
            "{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
            self.proto,
            self.node_id,
            self.name,
            self.api_port,
            self.ui_port,
            self.gpu_count,
            self.vram_total_bytes,
            self.models.join(","),
            self.pqc_fingerprint,
            self.open_endpoint,
            self.ts_unix
        )
    }

    fn sign(&mut self, secret: &str) {
        let mac = hmac_sha3_256(secret.as_bytes(), self.canonical_payload().as_bytes());
        self.auth_tag = to_hex(&mac);
    }

    fn verify(&self, secret: &str) -> bool {
        let Some(tag) = from_hex(&self.auth_tag) else {
            return false;
        };
        if tag.len() != 32 {
            return false;
        }
        let expected = hmac_sha3_256(secret.as_bytes(), self.canonical_payload().as_bytes());
        ct_eq(&tag, &expected)
    }
}

struct FleetInner {
    discovery_enabled: bool,
    routing_enabled: bool,
    require_fleet_secret: bool,
    allow_private_lan_only: bool,
    routing_strategy: String,
    fleet_secret: Option<String>,
    manual_peers: Vec<ManualPeerConfig>,
    peers: HashMap<String, FleetPeer>,
    local_info: LocalNodeInfo,
}

pub struct FleetManager {
    node_id: String,
    store_path: Option<PathBuf>,
    inner: RwLock<FleetInner>,
    routed_requests: AtomicU64,
    rr_cursor: AtomicU64,
}

impl FleetManager {
    pub fn default_store_path(port: u16) -> Option<PathBuf> {
        let home = std::env::var("HOME")
            .or_else(|_| std::env::var("USERPROFILE"))
            .ok()?;
        Some(PathBuf::from(home).join(".rad").join(format!("fleet_{port}.json")))
    }

    pub fn load_or_init(
        node_name: String,
        api_port: u16,
        ui_port: u16,
        backend: String,
        pqc_fingerprint: String,
        store_path: Option<PathBuf>,
    ) -> Arc<Self> {
        let persisted = store_path
            .as_ref()
            .and_then(|p| fs::read_to_string(p).ok())
            .and_then(|s| serde_json::from_str::<PersistedFleet>(&s).ok());
        let env_disc = std::env::var("RAD_LAN_DISCOVERY")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let env_route = std::env::var("RAD_LAN_ROUTING")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let (discovery_enabled, routing_enabled, require_fleet_secret, allow_private_lan_only, routing_strategy, fleet_secret, manual_peers) =
            if let Some(pf) = persisted {
                (
                    pf.discovery_enabled,
                    pf.routing_enabled,
                    pf.require_fleet_secret,
                    pf.allow_private_lan_only,
                    if pf.routing_strategy.is_empty() { default_routing_strategy() } else { pf.routing_strategy },
                    pf.fleet_secret,
                    pf.manual_peers,
                )
            } else {
                (env_disc, env_route, false, true, default_routing_strategy(), None, Vec::new())
            };
        let fp_slug: String = pqc_fingerprint
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .rev()
            .take(12)
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        let node_id = if fp_slug.is_empty() {
            format!("rad-{}-{api_port}", to_hex(&random_bytes(4)))
        } else {
            format!("rad-{fp_slug}-{api_port}")
        };
        let mut peers = HashMap::new();
        for mp in &manual_peers {
            if let Some((host, port, _)) = parse_http_host_port(&mp.api_url) {
                let ui_port_opt = mp.ui_url.as_deref().and_then(parse_http_host_port).map(|(_, p, _)| p);
                peers.insert(
                    mp.id.clone(),
                    FleetPeer {
                        id: mp.id.clone(),
                        name: mp.name.clone(),
                        host,
                        api_port: port,
                        ui_port: ui_port_opt,
                        api_url: mp.api_url.trim_end_matches('/').to_string(),
                        ui_url: mp.ui_url.clone(),
                        source: "manual".to_string(),
                        status: "probing".to_string(),
                        backend: "RAD".to_string(),
                        gpu_count: 0,
                        gpu_summary: "--".to_string(),
                        vram_used_bytes: 0,
                        vram_total_bytes: 0,
                        models: Vec::new(),
                        active_reqs: 0,
                        decode_tps: 0.0,
                        prefill_tps: 0.0,
                        latency_ms: 0.0,
                        pqc_fingerprint: String::new(),
                        pqc_verified: false,
                        open_endpoint: mp.api_key.is_none(),
                        last_seen_unix: 0,
                        version: String::new(),
                        git_commit: String::new(),
                        link_speed_mbps: 0,
                        link_label: String::new(),
                        measured_mbps: 0.0,
                        routing_enabled: mp.routing_enabled,
                        priority: mp.priority,
                        tags: mp.tags.clone(),
                        api_key: mp.api_key.clone(),
                    },
                );
            }
        }
        let (local_link_mbps, local_link_label) = detect_local_link_info();
        let local_info = LocalNodeInfo {
            node_id: node_id.clone(),
            name: node_name,
            host: detect_local_lan_ip(),
            api_port,
            ui_port,
            backend,
            gpu_count: 1,
            gpu_summary: String::new(),
            vram_used_bytes: 0,
            vram_total_bytes: 0,
            models: Vec::new(),
            active_reqs: 0,
            decode_tps: 0.0,
            prefill_tps: 0.0,
            pqc_fingerprint,
            open_endpoint: true,
            version: env!("CARGO_PKG_VERSION").to_string(),
            git_commit: String::new(),
            link_speed_mbps: local_link_mbps,
            link_label: local_link_label,
        };
        let mgr = Arc::new(Self {
            node_id,
            store_path,
            inner: RwLock::new(FleetInner {
                discovery_enabled,
                routing_enabled,
                require_fleet_secret,
                allow_private_lan_only,
                routing_strategy,
                fleet_secret,
                manual_peers,
                peers,
                local_info,
            }),
            routed_requests: AtomicU64::new(0),
            rr_cursor: AtomicU64::new(0),
        });
        Self::spawn_workers(mgr.clone());
        mgr
    }

    fn save_locked(&self, inner: &FleetInner) {
        let Some(ref path) = self.store_path else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let payload = PersistedFleet {
            discovery_enabled: inner.discovery_enabled,
            routing_enabled: inner.routing_enabled,
            require_fleet_secret: inner.require_fleet_secret,
            allow_private_lan_only: inner.allow_private_lan_only,
            routing_strategy: inner.routing_strategy.clone(),
            fleet_secret: inner.fleet_secret.clone(),
            manual_peers: inner.manual_peers.clone(),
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

    pub fn update_local(&self, info: LocalNodeInfo) {
        if let Ok(mut g) = self.inner.write() {
            let mut next = info;
            next.node_id = self.node_id.clone();
            if next.host.is_empty() {
                next.host = g.local_info.host.clone();
            }
            if next.version.is_empty() {
                next.version = env!("CARGO_PKG_VERSION").to_string();
            }
            if next.git_commit.is_empty() {
                next.git_commit = g.local_info.git_commit.clone();
            }
            if next.link_speed_mbps == 0 {
                next.link_speed_mbps = g.local_info.link_speed_mbps;
            }
            if next.link_label.is_empty() {
                next.link_label = g.local_info.link_label.clone();
            }
            g.local_info = next;
        }
    }

    pub fn update_config(
        &self,
        discovery_enabled: Option<bool>,
        routing_enabled: Option<bool>,
        require_fleet_secret: Option<bool>,
        allow_private_lan_only: Option<bool>,
        fleet_secret: Option<String>,
        generate_secret: bool,
    ) -> Value {
        self.update_config_full(
            discovery_enabled,
            routing_enabled,
            require_fleet_secret,
            allow_private_lan_only,
            None,
            fleet_secret,
            generate_secret,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update_config_full(
        &self,
        discovery_enabled: Option<bool>,
        routing_enabled: Option<bool>,
        require_fleet_secret: Option<bool>,
        allow_private_lan_only: Option<bool>,
        routing_strategy: Option<String>,
        fleet_secret: Option<String>,
        generate_secret: bool,
    ) -> Value {
        if let Ok(mut g) = self.inner.write() {
            if let Some(v) = discovery_enabled {
                g.discovery_enabled = v;
            }
            if let Some(v) = routing_enabled {
                g.routing_enabled = v;
            }
            if let Some(v) = require_fleet_secret {
                g.require_fleet_secret = v;
            }
            if let Some(v) = allow_private_lan_only {
                g.allow_private_lan_only = v;
            }
            if let Some(st) = routing_strategy {
                let s = st.trim().to_ascii_lowercase();
                if matches!(s.as_str(), "lowest-load" | "fastest-tps" | "lowest-latency" | "priority" | "round-robin") {
                    g.routing_strategy = s;
                }
            }
            if generate_secret {
                g.fleet_secret = Some(format!("rad_pqfleet_{}", to_hex(&random_bytes(32))));
            } else if let Some(sec) = fleet_secret {
                let s = sec.trim().to_string();
                if s.is_empty() {
                    g.fleet_secret = None;
                } else {
                    g.fleet_secret = Some(s);
                }
            }
            self.save_locked(&g);
        }
        self.snapshot_json()
    }

    pub fn add_manual_peer(
        &self,
        name: String,
        api_url: String,
        ui_url: Option<String>,
        api_key: Option<String>,
    ) -> Result<Value, String> {
        let (host, api_port, _) = parse_http_host_port(&api_url)
            .ok_or_else(|| "invalid API URL (expected http://host:port)".to_string())?;
        let allow_priv = self
            .inner
            .read()
            .map(|g| g.allow_private_lan_only)
            .unwrap_or(true);
        let _ = validate_lan_host(&host, allow_priv)?;
        let clean_api = format!("http://{host}:{api_port}");
        let clean_ui = ui_url
            .map(|u| u.trim().to_string())
            .filter(|u| !u.is_empty())
            .or_else(|| Some(format!("http://{host}:3342")));
        let ui_port_opt = clean_ui
            .as_deref()
            .and_then(parse_http_host_port)
            .map(|(_, p, _)| p);
        let label = if name.trim().is_empty() {
            format!("{host}:{api_port}")
        } else {
            name.trim().chars().take(64).collect()
        };
        let id = format!("peer-{}", to_hex(&random_bytes(6)));
        let key_opt = api_key.map(|k| k.trim().to_string()).filter(|k| !k.is_empty());
        let mp = ManualPeerConfig {
            id: id.clone(),
            name: label.clone(),
            api_url: clean_api.clone(),
            ui_url: clean_ui.clone(),
            api_key: key_opt.clone(),
            routing_enabled: true,
            priority: 50,
            tags: String::new(),
        };
        let peer = FleetPeer {
            id: id.clone(),
            name: label,
            host,
            api_port,
            ui_port: ui_port_opt,
            api_url: clean_api,
            ui_url: clean_ui,
            source: "manual".to_string(),
            status: "probing".to_string(),
            backend: "RAD".to_string(),
            gpu_count: 0,
            gpu_summary: "--".to_string(),
            vram_used_bytes: 0,
            vram_total_bytes: 0,
            models: Vec::new(),
            active_reqs: 0,
            decode_tps: 0.0,
            prefill_tps: 0.0,
            latency_ms: 0.0,
            pqc_fingerprint: String::new(),
            pqc_verified: false,
            open_endpoint: key_opt.is_none(),
            last_seen_unix: 0,
            version: String::new(),
            git_commit: String::new(),
            link_speed_mbps: 0,
            link_label: String::new(),
            measured_mbps: 0.0,
            routing_enabled: true,
            priority: 50,
            tags: String::new(),
            api_key: key_opt,
        };
        if let Ok(mut g) = self.inner.write() {
            g.manual_peers.retain(|m| m.api_url != mp.api_url);
            g.manual_peers.push(mp);
            g.peers.retain(|_, p| p.api_url != peer.api_url);
            g.peers.insert(id, peer);
            self.save_locked(&g);
        }
        self.probe_all_peers();
        if let Ok(mut g) = self.inner.write() {
            Self::dedup_peers_locked(&mut g);
        }
        Ok(self.snapshot_json())
    }

    fn dedup_peers_locked(g: &mut FleetInner) {
        let local_fp = g.local_info.pqc_fingerprint.clone();
        let local_port = g.local_info.api_port;
        let local_host = g.local_info.host.clone();
        g.peers.retain(|_, p| {
            let same_fp = !local_fp.is_empty() && !p.pqc_fingerprint.is_empty() && p.pqc_fingerprint == local_fp && p.api_port == local_port;
            let same_hp = !local_host.is_empty() && p.host == local_host && p.api_port == local_port;
            !(same_fp || same_hp)
        });
        let mut keys: Vec<String> = g.peers.keys().cloned().collect();
        keys.sort_by(|a, b| {
            let pa = &g.peers[a];
            let pb = &g.peers[b];
            let sa = if pa.source == "manual" { 0 } else { 1 };
            let sb = if pb.source == "manual" { 0 } else { 1 };
            sa.cmp(&sb).then_with(|| pb.last_seen_unix.cmp(&pa.last_seen_unix))
        });
        let mut seen_urls: Vec<String> = Vec::new();
        let mut seen_fps: Vec<(String, u16)> = Vec::new();
        let mut drop_ids: Vec<String> = Vec::new();
        for k in keys {
            let p = &g.peers[&k];
            let dup_url = seen_urls.iter().any(|u| u.eq_ignore_ascii_case(&p.api_url));
            let dup_fp = !p.pqc_fingerprint.is_empty()
                && seen_fps.iter().any(|(fp, port)| fp == &p.pqc_fingerprint && *port == p.api_port);
            if dup_url || dup_fp {
                drop_ids.push(k);
            } else {
                seen_urls.push(p.api_url.clone());
                if !p.pqc_fingerprint.is_empty() {
                    seen_fps.push((p.pqc_fingerprint.clone(), p.api_port));
                }
            }
        }
        for id in drop_ids {
            g.peers.remove(&id);
        }
    }

    pub fn remove_peer(&self, id: &str) -> Result<Value, String> {
        let mut g = self.inner.write().map_err(|_| "lock error".to_string())?;
        g.manual_peers.retain(|m| m.id != id);
        let removed = g.peers.remove(id).is_some();
        self.save_locked(&g);
        if !removed {
            return Err("peer not found".to_string());
        }
        drop(g);
        Ok(self.snapshot_json())
    }

    pub fn routing_enabled(&self) -> bool {
        self.inner.read().map(|g| g.routing_enabled).unwrap_or(false)
    }

    pub fn remote_models(&self) -> Vec<(String, String)> {
        let Ok(g) = self.inner.read() else {
            return Vec::new();
        };
        if !g.routing_enabled {
            return Vec::new();
        }
        let mut out = Vec::new();
        for p in g.peers.values() {
            if p.status == "online" && p.routing_enabled {
                for m in &p.models {
                    out.push((m.clone(), p.name.clone()));
                }
            }
        }
        out
    }

    pub fn select_peer_for_model(&self, model: &str, local_models: &[String]) -> Option<FleetPeer> {
        let g = self.inner.read().ok()?;
        if !g.routing_enabled {
            return None;
        }
        let want = model.trim();
        if want.is_empty() {
            return None;
        }
        if !want.eq_ignore_ascii_case("auto")
            && local_models.iter().any(|lm| lm.eq_ignore_ascii_case(want))
        {
            return None;
        }
        let mut candidates: Vec<FleetPeer> = g
            .peers
            .values()
            .filter(|p| {
                p.status == "online"
                    && p.routing_enabled
                    && (want.eq_ignore_ascii_case("auto")
                        || p.models.iter().any(|pm| pm.eq_ignore_ascii_case(want)))
            })
            .cloned()
            .collect();
        if candidates.is_empty() {
            return None;
        }
        match g.routing_strategy.as_str() {
            "fastest-tps" => {
                candidates.sort_by(|a, b| {
                    b.decode_tps
                        .total_cmp(&a.decode_tps)
                        .then_with(|| a.active_reqs.cmp(&b.active_reqs))
                        .then_with(|| a.latency_ms.total_cmp(&b.latency_ms))
                });
                candidates.into_iter().next()
            }
            "lowest-latency" => {
                candidates.sort_by(|a, b| {
                    a.latency_ms
                        .total_cmp(&b.latency_ms)
                        .then_with(|| a.active_reqs.cmp(&b.active_reqs))
                });
                candidates.into_iter().next()
            }
            "priority" => {
                candidates.sort_by(|a, b| {
                    b.priority
                        .cmp(&a.priority)
                        .then_with(|| a.active_reqs.cmp(&b.active_reqs))
                        .then_with(|| a.latency_ms.total_cmp(&b.latency_ms))
                });
                candidates.into_iter().next()
            }
            "round-robin" => {
                candidates.sort_by(|a, b| a.id.cmp(&b.id));
                let idx = (self.rr_cursor.fetch_add(1, Ordering::Relaxed) as usize) % candidates.len();
                Some(candidates.swap_remove(idx))
            }
            _ => {
                candidates.sort_by(|a, b| {
                    a.active_reqs
                        .cmp(&b.active_reqs)
                        .then_with(|| b.priority.cmp(&a.priority))
                        .then_with(|| a.latency_ms.total_cmp(&b.latency_ms))
                        .then_with(|| b.decode_tps.total_cmp(&a.decode_tps))
                });
                candidates.into_iter().next()
            }
        }
    }

    pub fn record_routed(&self) {
        self.routed_requests.fetch_add(1, Ordering::Relaxed);
    }

    pub fn probe_all_peers(&self) {
        let peers_list: Vec<FleetPeer> = self
            .inner
            .read()
            .map(|g| g.peers.values().cloned().collect())
            .unwrap_or_default();
        if peers_list.is_empty() {
            return;
        }
        let results: Vec<(String, FleetPeer)> = std::thread::scope(|s| {
            let handles: Vec<_> = peers_list
                .into_iter()
                .map(|peer| {
                    let id = peer.id.clone();
                    s.spawn(move || (id, probe_single_peer(&peer)))
                })
                .collect();
            handles
                .into_iter()
                .filter_map(|h| h.join().ok())
                .collect()
        });
        if let Ok(mut g) = self.inner.write() {
            for (id, updated) in results {
                if let Some(existing) = g.peers.get_mut(&id) {
                    existing.status = updated.status;
                    existing.latency_ms = updated.latency_ms;
                    if !updated.models.is_empty() {
                        existing.models = updated.models;
                    }
                    if !updated.pqc_fingerprint.is_empty() {
                        existing.pqc_fingerprint = updated.pqc_fingerprint;
                    }
                    existing.pqc_verified = updated.pqc_verified;
                    if updated.gpu_count > 0 {
                        existing.gpu_count = updated.gpu_count;
                        existing.gpu_summary = updated.gpu_summary;
                        existing.vram_used_bytes = updated.vram_used_bytes;
                        existing.vram_total_bytes = updated.vram_total_bytes;
                        existing.backend = updated.backend;
                        existing.decode_tps = updated.decode_tps;
                        existing.prefill_tps = updated.prefill_tps;
                        existing.active_reqs = updated.active_reqs;
                    }
                    if updated.last_seen_unix > 0 {
                        existing.last_seen_unix = updated.last_seen_unix;
                    }
                    if !updated.version.is_empty() {
                        existing.version = updated.version;
                    }
                    if !updated.git_commit.is_empty() {
                        existing.git_commit = updated.git_commit;
                    }
                    if updated.link_speed_mbps > 0 {
                        existing.link_speed_mbps = updated.link_speed_mbps;
                    }
                    if !updated.link_label.is_empty() {
                        existing.link_label = updated.link_label;
                    }
                    existing.open_endpoint = updated.open_endpoint;
                }
            }
            Self::dedup_peers_locked(&mut g);
        }
    }

    pub fn update_peer_policy(
        &self,
        id: &str,
        routing_enabled: Option<bool>,
        priority: Option<u8>,
        tags: Option<String>,
        name: Option<String>,
    ) -> Result<Value, String> {
        let mut g = self.inner.write().map_err(|_| "lock error".to_string())?;
        let Some(p) = g.peers.get_mut(id) else {
            return Err("peer not found".to_string());
        };
        if let Some(re) = routing_enabled {
            p.routing_enabled = re;
        }
        if let Some(pr) = priority {
            p.priority = pr.clamp(1, 100);
        }
        if let Some(t) = tags {
            p.tags = t.trim().chars().take(64).collect();
        }
        if let Some(n) = name {
            let trimmed = n.trim();
            if !trimmed.is_empty() {
                p.name = trimmed.chars().take(64).collect();
            }
        }
        let api_url = p.api_url.clone();
        let new_re = p.routing_enabled;
        let new_pr = p.priority;
        let new_tags = p.tags.clone();
        let new_name = p.name.clone();
        if let Some(mp) = g.manual_peers.iter_mut().find(|m| m.id == id || m.api_url == api_url) {
            mp.routing_enabled = new_re;
            mp.priority = new_pr;
            mp.tags = new_tags;
            mp.name = new_name;
        }
        self.save_locked(&g);
        drop(g);
        Ok(self.snapshot_json())
    }

    pub fn measure_peer_link_speed(&self, id: &str, megabytes: u32) -> Result<Value, String> {
        let peer = {
            let g = self.inner.read().map_err(|_| "lock error".to_string())?;
            g.peers.get(id).cloned().ok_or_else(|| "peer not found".to_string())?
        };
        let uport = peer.ui_port.ok_or_else(|| "peer has no Web UI port configured".to_string())?;
        let mb = megabytes.clamp(1, 16);
        let (rtt_ms, bytes_read, mbps) = run_tcp_link_benchmark(
            &peer.host,
            uport,
            mb,
            peer.api_key.as_deref(),
        )?;
        if let Ok(mut g) = self.inner.write() {
            if let Some(existing) = g.peers.get_mut(id) {
                existing.latency_ms = rtt_ms;
                existing.measured_mbps = mbps;
            }
        }
        Ok(json!({
            "ok": true,
            "peer_id": id,
            "peer_name": peer.name,
            "megabytes": mb,
            "bytes_read": bytes_read,
            "rtt_ms": rtt_ms,
            "measured_mbps": mbps,
            "fleet": self.snapshot_json(),
        }))
    }

    pub fn remote_update_peer_config(
        &self,
        id: &str,
        discovery_enabled: Option<bool>,
        routing_enabled: Option<bool>,
        require_api_key: Option<bool>,
        idle_unload_secs: Option<u64>,
    ) -> Result<Value, String> {
        let peer = {
            let g = self.inner.read().map_err(|_| "lock error".to_string())?;
            g.peers.get(id).cloned().ok_or_else(|| "peer not found".to_string())?
        };
        let uport = peer.ui_port.ok_or_else(|| "peer has no Web UI port configured".to_string())?;
        let mut results = serde_json::Map::new();
        if discovery_enabled.is_some() || routing_enabled.is_some() {
            let mut body = serde_json::Map::new();
            if let Some(d) = discovery_enabled {
                body.insert("discovery_enabled".to_string(), json!(d));
            }
            if let Some(r) = routing_enabled {
                body.insert("routing_enabled".to_string(), json!(r));
            }
            let bytes = serde_json::to_vec(&Value::Object(body)).map_err(|e| format!("{e}"))?;
            let (st, val) = http_json_call(
                &peer.host,
                uport,
                "POST",
                "/api/ui/fleet/config",
                Some(&bytes),
                peer.api_key.as_deref(),
                6,
            )?;
            if st < 200 || st >= 300 {
                return Err(format!("peer fleet config failed (HTTP {st})"));
            }
            results.insert("fleet_config".to_string(), val);
        }
        if let Some(req_key) = require_api_key {
            let bytes = serde_json::to_vec(&json!({"require_api_key": req_key})).map_err(|e| format!("{e}"))?;
            let (st, val) = http_json_call(
                &peer.host,
                uport,
                "POST",
                "/api/ui/security/policy",
                Some(&bytes),
                peer.api_key.as_deref(),
                6,
            )?;
            if st < 200 || st >= 300 {
                return Err(format!("peer security policy failed (HTTP {st})"));
            }
            results.insert("security_policy".to_string(), val);
        }
        if let Some(idle_s) = idle_unload_secs {
            let bytes = serde_json::to_vec(&json!({"idle_unload_secs": idle_s})).map_err(|e| format!("{e}"))?;
            let (st, val) = http_json_call(
                &peer.host,
                uport,
                "POST",
                "/api/ui/settings",
                Some(&bytes),
                peer.api_key.as_deref(),
                6,
            )?;
            if st < 200 || st >= 300 {
                return Err(format!("peer settings update failed (HTTP {st})"));
            }
            results.insert("settings".to_string(), val);
        }
        self.probe_all_peers();
        Ok(json!({
            "ok": true,
            "peer": peer.name,
            "results": results,
            "fleet": self.snapshot_json(),
        }))
    }

    pub fn remote_peer_action(&self, id: &str, action: &str) -> Result<Value, String> {
        let peer = {
            let g = self.inner.read().map_err(|_| "lock error".to_string())?;
            g.peers.get(id).cloned().ok_or_else(|| "peer not found".to_string())?
        };
        let uport = peer.ui_port.ok_or_else(|| "peer has no Web UI port configured".to_string())?;
        let (path, payload): (&str, Vec<u8>) = match action {
            "unload_all" => ("/api/ui/models/unload_all", b"{}".to_vec()),
            "flush_cache" => ("/api/ui/cache/clear", b"{}".to_vec()),
            "update_apply" => (
                "/api/ui/update/apply",
                b"{\"auto_restart\":true,\"force_reset\":false}".to_vec(),
            ),
            "restart" => ("/api/ui/update/restart", b"{}".to_vec()),
            _ => return Err(format!("unsupported peer action: {action}")),
        };
        let (st, val) = http_json_call(
            &peer.host,
            uport,
            "POST",
            path,
            Some(&payload),
            peer.api_key.as_deref(),
            10,
        )?;
        if st >= 200 && st < 300 {
            Ok(json!({"ok": true, "peer": peer.name, "action": action, "response": val}))
        } else {
            let err = val
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("remote peer action failed");
            Err(format!("{} (HTTP {}): {}", peer.name, st, err))
        }
    }

    pub fn update_all_online_peers(&self, auto_restart: bool, force_reset: bool) -> Value {
        let peers_list: Vec<FleetPeer> = self
            .inner
            .read()
            .map(|g| {
                g.peers
                    .values()
                    .filter(|p| p.status == "online" && p.ui_port.is_some())
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        let results: Vec<Value> = std::thread::scope(|s| {
            let handles: Vec<_> = peers_list
                .into_iter()
                .map(|p| {
                    s.spawn(move || {
                        let name = p.name.clone();
                        let id = p.id.clone();
                        let Some(uport) = p.ui_port else {
                            return json!({"id": id, "name": name, "ok": false, "error": "no ui port"});
                        };
                        let payload = serde_json::to_vec(&json!({
                            "auto_restart": auto_restart,
                            "force_reset": force_reset,
                        }))
                        .unwrap_or_default();
                        match http_json_call(
                            &p.host,
                            uport,
                            "POST",
                            "/api/ui/update/apply",
                            Some(&payload),
                            p.api_key.as_deref(),
                            8,
                        ) {
                            Ok((st, v)) if st >= 200 && st < 300 => json!({"id": id, "name": name, "ok": true, "response": v}),
                            Ok((st, v)) => json!({"id": id, "name": name, "ok": false, "error": format!("HTTP {st}: {v}")}),
                            Err(e) => json!({"id": id, "name": name, "ok": false, "error": e}),
                        }
                    })
                })
                .collect();
            handles.into_iter().filter_map(|h| h.join().ok()).collect()
        });
        json!({"ok": true, "triggered": results.len(), "results": results})
    }

    pub fn trigger_peer_update(&self, id: &str, auto_restart: bool, force_reset: bool) -> Result<Value, String> {
        let peer = {
            let g = self.inner.read().map_err(|_| "lock error".to_string())?;
            g.peers.get(id).cloned().ok_or_else(|| "peer not found".to_string())?
        };
        let uport = peer.ui_port.ok_or_else(|| "peer has no Web UI port configured".to_string())?;
        let payload = serde_json::to_vec(&json!({
            "auto_restart": auto_restart,
            "force_reset": force_reset,
        }))
        .map_err(|e| format!("{e}"))?;
        let (st, val) = http_json_call(
            &peer.host,
            uport,
            "POST",
            "/api/ui/update/apply",
            Some(&payload),
            peer.api_key.as_deref(),
            8,
        )?;
        if st >= 200 && st < 300 {
            Ok(json!({"ok": true, "peer": peer.name, "response": val}))
        } else {
            let err = val
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("peer update request failed");
            Err(format!("{} (HTTP {}): {}", peer.name, st, err))
        }
    }

    pub fn snapshot_json(&self) -> Value {
        let Ok(g) = self.inner.read() else {
            return json!({});
        };
        let now = now_unix();
        let mut peers: Vec<Value> = Vec::new();
        let mut online_nodes = 1usize;
        let mut total_gpus = g.local_info.gpu_count;
        let mut total_vram_used = g.local_info.vram_used_bytes;
        let mut total_vram_total = g.local_info.vram_total_bytes;
        let mut all_models: Vec<String> = g.local_info.models.clone();

        let mut sorted: Vec<&FleetPeer> = g.peers.values().collect();
        sorted.sort_by(|a, b| a.name.cmp(&b.name));
        for p in sorted {
            let is_live = p.status == "online"
                && (p.source == "manual" || now.saturating_sub(p.last_seen_unix) <= PEER_STALE_SECS);
            if is_live {
                online_nodes += 1;
                total_gpus += p.gpu_count;
                total_vram_used = total_vram_used.saturating_add(p.vram_used_bytes);
                total_vram_total = total_vram_total.saturating_add(p.vram_total_bytes);
                for m in &p.models {
                    if !all_models.iter().any(|x| x.eq_ignore_ascii_case(m)) {
                        all_models.push(m.clone());
                    }
                }
            }
            peers.push(json!({
                "id": p.id,
                "name": p.name,
                "host": p.host,
                "api_port": p.api_port,
                "ui_port": p.ui_port,
                "api_url": p.api_url,
                "ui_url": p.ui_url,
                "source": p.source,
                "status": if is_live { "online" } else { "offline" },
                "backend": p.backend,
                "gpu_count": p.gpu_count,
                "gpu_summary": p.gpu_summary,
                "vram_used_bytes": p.vram_used_bytes,
                "vram_total_bytes": p.vram_total_bytes,
                "models": p.models,
                "active_reqs": p.active_reqs,
                "decode_tps": p.decode_tps,
                "prefill_tps": p.prefill_tps,
                "latency_ms": p.latency_ms,
                "pqc_fingerprint": p.pqc_fingerprint,
                "pqc_verified": p.pqc_verified,
                "open_endpoint": p.open_endpoint,
                "has_api_key": p.api_key.is_some(),
                "last_seen_unix": p.last_seen_unix,
                "version": p.version,
                "git_commit": p.git_commit,
                "link_speed_mbps": p.link_speed_mbps,
                "link_label": p.link_label,
                "measured_mbps": p.measured_mbps,
                "routing_enabled": p.routing_enabled,
                "priority": p.priority,
                "tags": p.tags,
            }));
        }
        let secret_preview = g.fleet_secret.as_deref().map(|s| {
            let c: Vec<char> = s.chars().collect();
            if c.len() <= 10 {
                "*".repeat(c.len())
            } else {
                let h: String = c[..8].iter().collect();
                let t: String = c[c.len() - 4..].iter().collect();
                format!("{h}••••{t}")
            }
        });
        json!({
            "discovery_enabled": g.discovery_enabled,
            "routing_enabled": g.routing_enabled,
            "routing_strategy": g.routing_strategy,
            "require_fleet_secret": g.require_fleet_secret,
            "allow_private_lan_only": g.allow_private_lan_only,
            "fleet_secret_set": g.fleet_secret.is_some(),
            "fleet_secret_preview": secret_preview,
            "udp_port": FLEET_UDP_PORT,
            "routed_requests_total": self.routed_requests.load(Ordering::Relaxed),
            "store_path": self.store_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
            "local": g.local_info,
            "peers": peers,
            "totals": {
                "nodes": 1 + g.peers.len(),
                "online_nodes": online_nodes,
                "total_gpus": total_gpus,
                "vram_used_bytes": total_vram_used,
                "vram_total_bytes": total_vram_total,
                "total_models": all_models.len(),
                "models": all_models,
            }
        })
    }

    fn spawn_workers(mgr: Arc<Self>) {
        let tx_mgr = mgr.clone();
        std::thread::spawn(move || {
            let sock = UdpSocket::bind("0.0.0.0:0").ok();
            if let Some(ref s) = sock {
                let _ = s.set_broadcast(true);
                let _ = s.set_multicast_ttl_v4(2);
            }
            loop {
                std::thread::sleep(Duration::from_secs(3));
                let Some(ref s) = sock else {
                    continue;
                };
                let pkt_opt = {
                    let Ok(g) = tx_mgr.inner.read() else {
                        continue;
                    };
                    if !g.discovery_enabled {
                        None
                    } else {
                        let mut pkt = BeaconPacket {
                            proto: "rad-fleet-v1".to_string(),
                            node_id: g.local_info.node_id.clone(),
                            name: g.local_info.name.clone(),
                            api_port: g.local_info.api_port,
                            ui_port: g.local_info.ui_port,
                            backend: g.local_info.backend.clone(),
                            gpu_count: g.local_info.gpu_count,
                            gpu_summary: g.local_info.gpu_summary.clone(),
                            vram_used_bytes: g.local_info.vram_used_bytes,
                            vram_total_bytes: g.local_info.vram_total_bytes,
                            models: g.local_info.models.clone(),
                            active_reqs: g.local_info.active_reqs,
                            decode_tps: g.local_info.decode_tps,
                            prefill_tps: g.local_info.prefill_tps,
                            pqc_fingerprint: g.local_info.pqc_fingerprint.clone(),
                            open_endpoint: g.local_info.open_endpoint,
                            ts_unix: now_unix(),
                            version: g.local_info.version.clone(),
                            git_commit: g.local_info.git_commit.clone(),
                            link_speed_mbps: g.local_info.link_speed_mbps,
                            link_label: g.local_info.link_label.clone(),
                            auth_tag: String::new(),
                        };
                        if let Some(ref sec) = g.fleet_secret {
                            pkt.sign(sec);
                        }
                        serde_json::to_vec(&pkt).ok()
                    }
                };
                if let Some(bytes) = pkt_opt {
                    let _ = s.send_to(&bytes, SocketAddr::from((FLEET_MCAST_ADDR, FLEET_UDP_PORT)));
                    let _ = s.send_to(&bytes, SocketAddr::from((Ipv4Addr::BROADCAST, FLEET_UDP_PORT)));
                }
            }
        });

        let rx_mgr = mgr.clone();
        std::thread::spawn(move || {
            let Ok(sock) = UdpSocket::bind(SocketAddr::from((Ipv4Addr::UNSPECIFIED, FLEET_UDP_PORT))) else {
                return;
            };
            let _ = sock.join_multicast_v4(&FLEET_MCAST_ADDR, &Ipv4Addr::UNSPECIFIED);
            let _ = sock.set_read_timeout(Some(Duration::from_secs(2)));
            let mut buf = [0u8; 4096];
            loop {
                match sock.recv_from(&mut buf) {
                    Ok((n, src)) => {
                        let Ok(pkt) = serde_json::from_slice::<BeaconPacket>(&buf[..n]) else {
                            continue;
                        };
                        if pkt.proto != "rad-fleet-v1" || pkt.node_id == rx_mgr.node_id {
                            continue;
                        }
                        let now = now_unix();
                        if now.abs_diff(pkt.ts_unix) > BEACON_REPLAY_WINDOW_SECS {
                            continue;
                        }
                        if let Ok(mut g) = rx_mgr.inner.write() {
                            if !g.discovery_enabled {
                                continue;
                            }
                            if g.allow_private_lan_only && !is_private_lan_ip(src.ip()) {
                                continue;
                            }
                            if g.require_fleet_secret {
                                let Some(ref sec) = g.fleet_secret else {
                                    continue;
                                };
                                if !pkt.verify(sec) {
                                    continue;
                                }
                            } else if let Some(ref sec) = g.fleet_secret {
                                if !pkt.auth_tag.is_empty() && !pkt.verify(sec) {
                                    continue;
                                }
                            }
                            let host = src.ip().to_string();
                            let api_url = format!("http://{host}:{}", pkt.api_port);
                            let ui_url = if pkt.ui_port > 0 {
                                Some(format!("http://{host}:{}", pkt.ui_port))
                            } else {
                                None
                            };
                            let is_self_fp = !pkt.pqc_fingerprint.is_empty()
                                && pkt.pqc_fingerprint == g.local_info.pqc_fingerprint
                                && pkt.api_port == g.local_info.api_port;
                            if is_self_fp {
                                continue;
                            }
                            if let Some(existing) = g.peers.values_mut().find(|p| {
                                p.api_url == api_url
                                    || (!pkt.pqc_fingerprint.is_empty()
                                        && p.pqc_fingerprint == pkt.pqc_fingerprint
                                        && p.api_port == pkt.api_port)
                            }) {
                                existing.status = "online".to_string();
                                existing.backend = pkt.backend;
                                existing.gpu_count = pkt.gpu_count;
                                existing.gpu_summary = pkt.gpu_summary;
                                existing.vram_used_bytes = pkt.vram_used_bytes;
                                existing.vram_total_bytes = pkt.vram_total_bytes;
                                if !pkt.models.is_empty() {
                                    existing.models = pkt.models;
                                }
                                existing.active_reqs = pkt.active_reqs;
                                existing.decode_tps = pkt.decode_tps;
                                existing.prefill_tps = pkt.prefill_tps;
                                if !pkt.pqc_fingerprint.is_empty() {
                                    existing.pqc_fingerprint = pkt.pqc_fingerprint;
                                }
                                existing.open_endpoint = pkt.open_endpoint;
                                if !pkt.version.is_empty() {
                                    existing.version = pkt.version;
                                }
                                if !pkt.git_commit.is_empty() {
                                    existing.git_commit = pkt.git_commit;
                                }
                                if pkt.link_speed_mbps > 0 {
                                    existing.link_speed_mbps = pkt.link_speed_mbps;
                                }
                                if !pkt.link_label.is_empty() {
                                    existing.link_label = pkt.link_label;
                                }
                                existing.last_seen_unix = now;
                            } else {
                                g.peers.insert(
                                    pkt.node_id.clone(),
                                    FleetPeer {
                                        id: pkt.node_id,
                                        name: pkt.name,
                                        host,
                                        api_port: pkt.api_port,
                                        ui_port: if pkt.ui_port > 0 { Some(pkt.ui_port) } else { None },
                                        api_url,
                                        ui_url,
                                        source: "lan-udp".to_string(),
                                        status: "online".to_string(),
                                        backend: pkt.backend,
                                        gpu_count: pkt.gpu_count,
                                        gpu_summary: pkt.gpu_summary,
                                        vram_used_bytes: pkt.vram_used_bytes,
                                        vram_total_bytes: pkt.vram_total_bytes,
                                        models: pkt.models,
                                        active_reqs: pkt.active_reqs,
                                        decode_tps: pkt.decode_tps,
                                        prefill_tps: pkt.prefill_tps,
                                        latency_ms: 1.0,
                                        pqc_fingerprint: pkt.pqc_fingerprint,
                                        pqc_verified: false,
                                        open_endpoint: pkt.open_endpoint,
                                        last_seen_unix: now,
                                        version: pkt.version,
                                        git_commit: pkt.git_commit,
                                        link_speed_mbps: pkt.link_speed_mbps,
                                        link_label: pkt.link_label,
                                        measured_mbps: 0.0,
                                        routing_enabled: true,
                                        priority: 50,
                                        tags: String::new(),
                                        api_key: None,
                                    },
                                );
                            }
                            Self::dedup_peers_locked(&mut g);
                        }
                    }
                    Err(_) => {
                        if let Ok(mut g) = rx_mgr.inner.write() {
                            let now = now_unix();
                            g.peers.retain(|_, p| {
                                p.source == "manual" || now.saturating_sub(p.last_seen_unix) <= PEER_STALE_SECS
                            });
                            Self::dedup_peers_locked(&mut g);
                        }
                    }
                }
            }
        });

        let probe_mgr = mgr;
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(Duration::from_secs(8));
                let has_peers = probe_mgr
                    .inner
                    .read()
                    .map(|g| !g.peers.is_empty())
                    .unwrap_or(false);
                if has_peers {
                    probe_mgr.probe_all_peers();
                }
            }
        });
    }
}

fn detect_local_lan_ip() -> String {
    if let Ok(s) = UdpSocket::bind("0.0.0.0:0") {
        if s.connect("192.168.1.1:80").is_ok() {
            if let Ok(addr) = s.local_addr() {
                let ip = addr.ip();
                if !ip.is_unspecified() {
                    return ip.to_string();
                }
            }
        }
    }
    "127.0.0.1".to_string()
}

#[allow(dead_code)]
fn format_speed_label(mbps: u32) -> String {
    if mbps >= 1000 {
        if mbps % 1000 == 0 {
            format!("{} GbE", mbps / 1000)
        } else {
            format!("{:.1} Gbps", mbps as f64 / 1000.0)
        }
    } else if mbps > 0 {
        format!("{mbps} Mbps")
    } else {
        "LAN".to_string()
    }
}

pub fn detect_local_link_info() -> (u32, String) {
    static CACHED_LINK: std::sync::OnceLock<(u32, String)> = std::sync::OnceLock::new();
    CACHED_LINK
        .get_or_init(|| {
            #[cfg(target_os = "linux")]
            {
                let mut lan_mbps: u32 = 0;
                let mut rdma_speeds: Vec<u32> = Vec::new();
                let default_iface = std::process::Command::new("ip")
                    .args(["route", "get", "1.1.1.1"])
                    .output()
                    .ok()
                    .filter(|o| o.status.success())
                    .and_then(|o| {
                        let s = String::from_utf8_lossy(&o.stdout);
                        let toks: Vec<&str> = s.split_whitespace().collect();
                        toks.iter()
                            .position(|t| *t == "dev")
                            .and_then(|i| toks.get(i + 1))
                            .map(|d| d.to_string())
                    });
                if let Ok(rd) = fs::read_dir("/sys/class/net") {
                    for ent in rd.flatten() {
                        let name = ent.file_name().to_string_lossy().into_owned();
                        if name == "lo" || name.starts_with("docker") || name.starts_with("br-") || name.starts_with("veth") {
                            continue;
                        }
                        let st = fs::read_to_string(ent.path().join("operstate")).unwrap_or_default();
                        if st.trim() != "up" {
                            continue;
                        }
                        let sp = fs::read_to_string(ent.path().join("speed"))
                            .ok()
                            .and_then(|s| s.trim().parse::<i64>().ok())
                            .unwrap_or(-1);
                        if sp <= 0 {
                            continue;
                        }
                        let sp_u32 = sp as u32;
                        if default_iface.as_deref() == Some(name.as_str()) {
                            lan_mbps = sp_u32;
                        } else if sp_u32 >= 25_000 {
                            rdma_speeds.push(sp_u32);
                        } else if lan_mbps == 0 {
                            lan_mbps = sp_u32;
                        }
                    }
                }
                if lan_mbps > 0 && !rdma_speeds.is_empty() {
                    let max_rdma = *rdma_speeds.iter().max().unwrap_or(&0);
                    let lbl = if rdma_speeds.len() > 1 {
                        format!("{} + {}x{}G RoCE", format_speed_label(lan_mbps), rdma_speeds.len(), max_rdma / 1000)
                    } else {
                        format!("{} + {}G RoCE", format_speed_label(lan_mbps), max_rdma / 1000)
                    };
                    return (lan_mbps, lbl);
                }
                if lan_mbps > 0 {
                    return (lan_mbps, format_speed_label(lan_mbps));
                }
            }
            #[cfg(target_os = "macos")]
            {
                let def_if = std::process::Command::new("route")
                    .args(["-n", "get", "default"])
                    .output()
                    .ok()
                    .filter(|o| o.status.success())
                    .and_then(|o| {
                        String::from_utf8_lossy(&o.stdout)
                            .lines()
                            .find(|l| l.trim_start().starts_with("interface:"))
                            .and_then(|l| l.split(':').nth(1))
                            .map(|s| s.trim().to_string())
                    })
                    .unwrap_or_else(|| "en0".to_string());
                if let Ok(out) = std::process::Command::new("ifconfig").arg(&def_if).output() {
                    let txt = String::from_utf8_lossy(&out.stdout);
                    for (needle, mbps, lbl) in [
                        ("10Gbase", 10_000u32, "10 GbE"),
                        ("5000Base", 5_000, "5 GbE"),
                        ("2500Base", 2_500, "2.5 GbE"),
                        ("1000base", 1_000, "1 GbE"),
                        ("100base", 100, "100 Mbps"),
                    ] {
                        if txt.contains(needle) {
                            return (mbps, lbl.to_string());
                        }
                    }
                }
                if let Ok(out) = std::process::Command::new("system_profiler")
                    .arg("SPAirPortDataType")
                    .output()
                {
                    let txt = String::from_utf8_lossy(&out.stdout);
                    for line in txt.lines() {
                        if let Some(rest) = line.trim().strip_prefix("Transmit Rate:") {
                            if let Ok(rate) = rest.trim().parse::<u32>() {
                                if rate > 0 {
                                    let lbl = if rate >= 1000 {
                                        format!("{:.1} Gbps Wi-Fi", rate as f64 / 1000.0)
                                    } else {
                                        format!("{rate} Mbps Wi-Fi")
                                    };
                                    return (rate, lbl);
                                }
                            }
                        }
                    }
                }
                return (1000, "Wi-Fi / LAN".to_string());
            }
            #[cfg(target_os = "windows")]
            {
                return (1000, "1 GbE LAN".to_string());
            }
            #[allow(unreachable_code)]
            (0, "LAN".to_string())
        })
        .clone()
}

fn run_tcp_link_benchmark(
    host: &str,
    ui_port: u16,
    megabytes: u32,
    api_key: Option<&str>,
) -> Result<(f64, usize, f64), String> {
    let addr = format!("{host}:{ui_port}");
    use std::net::ToSocketAddrs;
    let sa = addr
        .to_socket_addrs()
        .map_err(|e| format!("{e}"))?
        .next()
        .ok_or_else(|| "no socket addr".to_string())?;
    let t_conn = Instant::now();
    let mut stream = TcpStream::connect_timeout(&sa, Duration::from_secs(5))
        .map_err(|e| format!("{e}"))?;
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    let mut req = format!(
        "GET /api/ui/fleet/linkpayload?mb={megabytes} HTTP/1.1\r\nHost: {host}:{ui_port}\r\nConnection: close\r\n"
    );
    if let Some(k) = api_key {
        req.push_str(&format!("Authorization: Bearer {k}\r\n"));
    }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes()).map_err(|e| format!("{e}"))?;
    let mut buf = vec![0u8; 65536];
    let mut first_read = false;
    let mut rtt_ms = 0.0f64;
    let mut t_data = Instant::now();
    let mut total_bytes = 0usize;
    loop {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if !first_read {
                    rtt_ms = t_conn.elapsed().as_secs_f64() * 1000.0;
                    t_data = Instant::now();
                    first_read = true;
                }
                total_bytes += n;
            }
            Err(e) => return Err(format!("link benchmark read error: {e}")),
        }
    }
    if total_bytes < 65536 {
        return Err("peer did not return link benchmark payload (update peer to v0.91.0)".to_string());
    }
    let elapsed = t_data.elapsed().as_secs_f64().max(0.0005);
    let mbps = (total_bytes as f64 * 8.0) / (elapsed * 1_000_000.0);
    Ok((rtt_ms, total_bytes, mbps))
}

fn http_json_call(
    host: &str,
    port: u16,
    method: &str,
    path: &str,
    body: Option<&[u8]>,
    api_key: Option<&str>,
    timeout_secs: u64,
) -> Result<(u16, Value), String> {
    let addr = format!("{host}:{port}");
    use std::net::ToSocketAddrs;
    let sa = addr
        .to_socket_addrs()
        .map_err(|e| format!("{e}"))?
        .next()
        .ok_or_else(|| "no socket addr".to_string())?;
    let mut stream = TcpStream::connect_timeout(&sa, Duration::from_secs(timeout_secs))
        .map_err(|e| format!("{e}"))?;
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(timeout_secs)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(timeout_secs)));
    let body_bytes = body.unwrap_or(&[]);
    let mut req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\nAccept: application/json\r\n"
    );
    if let Some(k) = api_key {
        req.push_str(&format!("Authorization: Bearer {k}\r\n"));
    }
    if !body_bytes.is_empty() {
        req.push_str("Content-Type: application/json\r\n");
        req.push_str(&format!("Content-Length: {}\r\n", body_bytes.len()));
    }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes()).map_err(|e| format!("{e}"))?;
    if !body_bytes.is_empty() {
        stream.write_all(body_bytes).map_err(|e| format!("{e}"))?;
    }
    let mut raw = Vec::new();
    let _ = stream.read_to_end(&mut raw);
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response".to_string())?;
    let hdr_str = String::from_utf8_lossy(&raw[..split]);
    let status = hdr_str
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(0);
    let is_chunked = hdr_str
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked");
    let body_slice = &raw[split + 4..];
    let decoded = if is_chunked {
        decode_chunked(body_slice)
    } else {
        body_slice.to_vec()
    };
    let val: Value = serde_json::from_slice(&decoded).unwrap_or_else(|_| json!({}));
    Ok((status, val))
}

fn decode_chunked(mut src: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    while !src.is_empty() {
        let Some(pos) = src.windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let sz_str = String::from_utf8_lossy(&src[..pos]);
        let sz = usize::from_str_radix(sz_str.split(';').next().unwrap_or("").trim(), 16).unwrap_or(0);
        src = &src[pos + 2..];
        if sz == 0 || src.len() < sz {
            break;
        }
        out.extend_from_slice(&src[..sz]);
        src = &src[sz..];
        if src.starts_with(b"\r\n") {
            src = &src[2..];
        }
    }
    out
}

fn verify_peer_pqc(host: &str, ui_port: u16, api_key: Option<&str>) -> Option<(String, bool)> {
    let (st, info) = http_json_call(host, ui_port, "GET", "/api/ui/security/pqc", None, api_key, 3).ok()?;
    if st != 200 {
        return None;
    }
    let ek_hex = info.get("ek_hex").and_then(|v| v.as_str())?;
    let ek = from_hex(ek_hex)?;
    if ek.len() != MLKEM1024_EK_BYTES {
        return None;
    }
    let fp = pq_fingerprint(&ek);
    let m_v = random_bytes(32);
    let mut m = [0u8; 32];
    m.copy_from_slice(&m_v);
    let (ss, ct) = mlkem1024_encaps_deterministic(&ek, &m).ok()?;
    let nonce = to_hex(&random_bytes(16));
    let payload = json!({
        "ciphertext_hex": to_hex(&ct),
        "client_nonce": nonce,
    });
    let payload_bytes = serde_json::to_vec(&payload).ok()?;
    let (hst, hresp) = http_json_call(
        host,
        ui_port,
        "POST",
        "/api/ui/security/pqc/handshake",
        Some(&payload_bytes),
        api_key,
        3,
    )
    .ok()?;
    if hst != 200 || hresp.get("ok").and_then(|v| v.as_bool()) != Some(true) {
        return Some((fp, false));
    }
    let got_proof = hresp.get("proof_sha3").and_then(|v| v.as_str())?;
    let derived = hkdf_sha3_256(&ss, nonce.as_bytes(), b"rad-mlkem1024-handshake-v1");
    let expected = to_hex(&hmac_sha3_256(&derived, b"rad-pqc-verified"));
    Some((fp, ct_eq(got_proof.as_bytes(), expected.as_bytes())))
}

fn probe_single_peer(peer: &FleetPeer) -> FleetPeer {
    let mut out = peer.clone();
    let t0 = Instant::now();
    let res = http_json_call(
        &peer.host,
        peer.api_port,
        "GET",
        "/v1/models",
        None,
        peer.api_key.as_deref(),
        3,
    );
    match res {
        Ok((st, val)) if st == 200 || st == 401 => {
            out.status = "online".to_string();
            out.latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
            out.last_seen_unix = now_unix();
            if st == 200 {
                if let Some(arr) = val.get("data").and_then(|v| v.as_array()) {
                    let mods: Vec<String> = arr
                        .iter()
                        .filter(|m| m.get("routed").and_then(|v| v.as_bool()) != Some(true))
                        .filter_map(|m| m.get("id").and_then(|v| v.as_str()).map(|s| s.to_string()))
                        .collect();
                    if !mods.is_empty() {
                        out.models = mods;
                    }
                }
            }
        }
        _ => {
            if let Ok((200, _)) = http_json_call(&peer.host, peer.api_port, "GET", "/health", None, None, 2) {
                out.status = "online".to_string();
                out.latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
                out.last_seen_unix = now_unix();
            } else {
                out.status = "offline".to_string();
                return out;
            }
        }
    }
    if let Some(uport) = peer.ui_port {
        if let Some((fp, ok)) = verify_peer_pqc(&peer.host, uport, peer.api_key.as_deref()) {
            out.pqc_fingerprint = fp;
            out.pqc_verified = ok;
        }
        if let Ok((200, snap)) = http_json_call(
            &peer.host,
            uport,
            "GET",
            "/api/ui/snapshot",
            None,
            peer.api_key.as_deref(),
            3,
        ) {
            if let Some(v) = snap.get("version").and_then(|v| v.as_str()) {
                if !v.is_empty() {
                    out.version = v.to_string();
                }
            }
            let mut got_local_hw = false;
            let mut got_local_models = false;
            if let Some(loc) = snap.get("fleet").and_then(|f| f.get("local")) {
                let lc = loc.get("gpu_count").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let lt = loc.get("vram_total_bytes").and_then(|v| v.as_u64()).unwrap_or(0);
                let lu = loc.get("vram_used_bytes").and_then(|v| v.as_u64()).unwrap_or(0);
                let ls = loc.get("gpu_summary").and_then(|v| v.as_str()).unwrap_or("");
                if let Some(gc) = loc.get("git_commit").and_then(|v| v.as_str()) {
                    if !gc.is_empty() {
                        out.git_commit = gc.to_string();
                    }
                }
                if let Some(lv) = loc.get("version").and_then(|v| v.as_str()) {
                    if !lv.is_empty() {
                        out.version = lv.to_string();
                    }
                }
                if let Some(lb) = loc.get("backend").and_then(|v| v.as_str()) {
                    if !lb.is_empty() {
                        out.backend = lb.to_string();
                    }
                }
                if let Some(lmbps) = loc.get("link_speed_mbps").and_then(|v| v.as_u64()) {
                    if lmbps > 0 {
                        out.link_speed_mbps = lmbps as u32;
                    }
                }
                if let Some(llbl) = loc.get("link_label").and_then(|v| v.as_str()) {
                    if !llbl.is_empty() {
                        out.link_label = llbl.to_string();
                    }
                }
                if let Some(oe) = loc.get("open_endpoint").and_then(|v| v.as_bool()) {
                    out.open_endpoint = oe;
                }
                if let Some(lmods) = loc.get("models").and_then(|v| v.as_array()) {
                    let parsed: Vec<String> = lmods
                        .iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect();
                    if !parsed.is_empty() {
                        out.models = parsed;
                        got_local_models = true;
                    }
                }
                if lc > 0 && lt > 0 {
                    out.gpu_count = lc;
                    if !ls.is_empty() {
                        out.gpu_summary = ls.to_string();
                    }
                    out.vram_used_bytes = lu;
                    out.vram_total_bytes = lt;
                    got_local_hw = true;
                }
            }
            if !got_local_hw {
                if let Some(hw) = snap.get("hardware") {
                    if let Some(b) = hw.get("backend").and_then(|v| v.as_str()) {
                        out.backend = b.to_string();
                    }
                    let mut used = 0u64;
                    let mut tot = 0u64;
                    let mut cnt = 0usize;
                    let mut gname = String::new();
                    if let Some(nodes) = hw
                        .get("cluster")
                        .and_then(|c| c.get("nodes"))
                        .and_then(|n| n.as_array())
                    {
                        if !nodes.is_empty() {
                            for n in nodes {
                                cnt += 1;
                                used = used.saturating_add(n.get("vram_used_bytes").and_then(|v| v.as_u64()).unwrap_or(0));
                                tot = tot.saturating_add(n.get("vram_total_bytes").and_then(|v| v.as_u64()).unwrap_or(0));
                                if gname.is_empty() {
                                    gname = n.get("gpu_name").and_then(|v| v.as_str()).unwrap_or("").to_string();
                                }
                            }
                        }
                    }
                    if cnt == 0 {
                        if let Some(gpus) = hw.get("gpus").and_then(|v| v.as_array()) {
                            let active_n = snap
                                .get("model")
                                .and_then(|m| m.get("gpu_count"))
                                .and_then(|v| v.as_u64())
                                .map(|n| n as usize)
                                .unwrap_or(gpus.len())
                                .max(1)
                                .min(gpus.len().max(1));
                            for g in gpus.iter().take(active_n) {
                                cnt += 1;
                                used = used.saturating_add(g.get("vram_used_bytes").and_then(|v| v.as_u64()).unwrap_or(0));
                                tot = tot.saturating_add(g.get("vram_total_bytes").and_then(|v| v.as_u64()).unwrap_or(0));
                                if gname.is_empty() {
                                    gname = g.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
                                }
                            }
                        }
                    }
                    if cnt > 0 {
                        out.gpu_count = cnt;
                        out.gpu_summary = if cnt > 1 {
                            format!("{cnt}x {gname}")
                        } else {
                            gname
                        };
                        out.vram_used_bytes = used;
                        out.vram_total_bytes = tot;
                    }
                }
            }
            if let Some(sum) = snap.get("summary") {
                out.decode_tps = sum
                    .get("display_decode_tps")
                    .or_else(|| sum.get("live_decode_tps"))
                    .and_then(|v| v.as_f64())
                    .unwrap_or(out.decode_tps);
                out.prefill_tps = sum
                    .get("last_prefill_tps")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(out.prefill_tps);
            }
            if let Some(cnts) = snap.get("counters") {
                out.active_reqs = cnts.get("requests_active").and_then(|v| v.as_u64()).unwrap_or(0);
            }
            if !got_local_models {
                if let Some(mname) = snap
                    .get("model")
                    .and_then(|m| m.get("name"))
                    .and_then(|v| v.as_str())
                {
                    if !mname.is_empty() && !out.models.iter().any(|x| x.eq_ignore_ascii_case(mname)) {
                        out.models.push(mname.to_string());
                    }
                }
            }
        }
    }
    out
}

pub async fn proxy_post_json_to_peer(
    peer: FleetPeer,
    path: String,
    body_bytes: Vec<u8>,
    client_auth: Option<String>,
) -> Response {
    let peer_name = peer.name.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<(u16, String, Vec<u8>), String> {
        let addr = format!("{}:{}", peer.host, peer.api_port);
        use std::net::ToSocketAddrs;
        let sa = addr
            .to_socket_addrs()
            .map_err(|e| format!("{e}"))?
            .next()
            .ok_or_else(|| "peer address unavailable".to_string())?;
        let mut stream = TcpStream::connect_timeout(&sa, Duration::from_secs(5))
            .map_err(|e| format!("peer connect failed: {e}"))?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(300)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
        let mut hdr = format!(
            "POST {path} HTTP/1.1\r\nHost: {}:{}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n",
            peer.host,
            peer.api_port,
            body_bytes.len()
        );
        if let Some(ref k) = peer.api_key {
            hdr.push_str(&format!("Authorization: Bearer {k}\r\n"));
        } else if let Some(ref ca) = client_auth {
            hdr.push_str(&format!("Authorization: {ca}\r\n"));
        }
        hdr.push_str("\r\n");
        stream.write_all(hdr.as_bytes()).map_err(|e| format!("{e}"))?;
        stream.write_all(&body_bytes).map_err(|e| format!("{e}"))?;

        let mut reader = BufReader::new(stream);
        let mut status_line = String::new();
        reader.read_line(&mut status_line).map_err(|e| format!("{e}"))?;
        let status = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|c| c.parse::<u16>().ok())
            .unwrap_or(502);
        let mut content_type = "application/json".to_string();
        let mut chunked = false;
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line).map_err(|e| format!("{e}"))?;
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((k, v)) = line.split_once(':') {
                let kl = k.trim().to_ascii_lowercase();
                let vv = v.trim();
                if kl == "content-type" {
                    content_type = vv.to_string();
                } else if kl == "transfer-encoding" && vv.to_ascii_lowercase().contains("chunked") {
                    chunked = true;
                }
            }
        }
        let mut raw_body = Vec::new();
        let _ = reader.read_to_end(&mut raw_body);
        let final_body = if chunked {
            decode_chunked(&raw_body)
        } else {
            raw_body
        };
        Ok((status, content_type, final_body))
    })
    .await;

    match res {
        Ok(Ok((st, ct, bytes))) => {
            let sc = StatusCode::from_u16(st).unwrap_or(StatusCode::BAD_GATEWAY);
            let mut resp = Response::builder()
                .status(sc)
                .body(Body::from(bytes))
                .unwrap_or_else(|_| StatusCode::BAD_GATEWAY.into_response());
            if let Ok(v) = HeaderValue::from_str(&ct) {
                resp.headers_mut().insert(header::CONTENT_TYPE, v);
            }
            if let Ok(v) = HeaderValue::from_str(&peer_name) {
                resp.headers_mut().insert("x-rad-routed-peer", v);
            }
            resp
        }
        Ok(Err(e)) => (
            StatusCode::BAD_GATEWAY,
            axum::Json(json!({"error": {"message": format!("LAN peer routing error: {e}"), "type": "fleet_error"}})),
        )
            .into_response(),
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            axum::Json(json!({"error": {"message": format!("LAN peer task error: {e}"), "type": "fleet_error"}})),
        )
            .into_response(),
    }
}

pub fn extract_auth_header(headers: &HeaderMap) -> Option<String> {
    headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string())
        .or_else(|| {
            headers
                .get("x-api-key")
                .and_then(|v| v.to_str().ok())
                .map(|k| format!("Bearer {k}"))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn private_lan_ip_guard_blocks_public_ssrf() {
        assert!(is_private_lan_ip(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 149))));
        assert!(is_private_lan_ip(IpAddr::V4(Ipv4Addr::new(10, 100, 232, 2))));
        assert!(is_private_lan_ip(IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1))));
        assert!(!is_private_lan_ip(IpAddr::V4(Ipv4Addr::new(8, 8, 8, 8))));
        assert!(!is_private_lan_ip(IpAddr::V4(Ipv4Addr::new(1, 1, 1, 1))));
    }

    #[test]
    fn beacon_hmac_sha3_authentication() {
        let mut pkt = BeaconPacket {
            proto: "rad-fleet-v1".to_string(),
            node_id: "rad-test-8088".to_string(),
            name: "r9700".to_string(),
            api_port: 8088,
            ui_port: 3342,
            backend: "ROCm".to_string(),
            gpu_count: 1,
            gpu_summary: "AMD Radeon AI PRO R9700".to_string(),
            vram_used_bytes: 27_000_000_000,
            vram_total_bytes: 34_000_000_000,
            models: vec!["qwen4-35b-a3b".to_string()],
            active_reqs: 0,
            decode_tps: 440.0,
            prefill_tps: 5500.0,
            pqc_fingerprint: "mlkem1024:deadbeef".to_string(),
            open_endpoint: true,
            ts_unix: now_unix(),
            version: "0.91.0".to_string(),
            git_commit: "test123".to_string(),
            link_speed_mbps: 1000,
            link_label: "1 GbE".to_string(),
            auth_tag: String::new(),
        };
        pkt.sign("rad_pqfleet_secret_2026");
        assert!(pkt.verify("rad_pqfleet_secret_2026"));
        assert!(!pkt.verify("wrong_secret"));
        pkt.api_port = 9999;
        assert!(!pkt.verify("rad_pqfleet_secret_2026"));
    }
}
