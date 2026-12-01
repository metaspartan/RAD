use serde::{Deserialize, Serialize};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const DEFAULT_DISCOVERY_PORT: u16 = 6734;
pub const DEFAULT_RPC_PORT: u16 = 6735;
pub const MULTICAST_ADDR: Ipv4Addr = Ipv4Addr::new(239, 255, 77, 33);
const BEACON_MAGIC: &[u8; 4] = b"RADC";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum LinkKind {
    Ethernet1G,
    Ethernet10G,
    Thunderbolt4,
    Thunderbolt5,
    Rdma,
}

impl LinkKind {
    pub fn est_bandwidth_gbps(self) -> f64 {
        match self {
            Self::Ethernet1G => 1.0,
            Self::Ethernet10G => 10.0,
            Self::Thunderbolt4 => 32.0,
            Self::Thunderbolt5 => 80.0,
            Self::Rdma => 200.0,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Ethernet1G => "1GbE",
            Self::Ethernet10G => "10GbE",
            Self::Thunderbolt4 => "TB4",
            Self::Thunderbolt5 => "TB5",
            Self::Rdma => "RDMA",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeCapability {
    pub node_id: String,
    pub hostname: String,
    pub backend: String,
    pub chip: String,
    pub vram_bytes: u64,
    pub mem_bw_gbps: f64,
    pub rpc_port: u16,
    pub http_port: u16,
    pub link: LinkKind,
    pub rdma_available: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerInfo {
    pub cap: NodeCapability,
    pub addr: SocketAddr,
    pub rtt_us: f64,
    pub link_gbps: f64,
    pub last_seen_ms: u64,
}

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub fn detect_local_capability(rpc_port: u16, http_port: u16) -> NodeCapability {
    let hostname = std::env::var("HOSTNAME")
        .or_else(|_| std::env::var("COMPUTERNAME"))
        .unwrap_or_else(|_| {
            std::process::Command::new("hostname")
                .output()
                .ok()
                .and_then(|o| String::from_utf8(o.stdout).ok())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "rad-node".to_string())
        });
    let pid = std::process::id();
    let node_id = format!("{hostname}-{pid}-{rpc_port}");
    let (backend, chip, vram_bytes, mem_bw_gbps) = probe_hardware_profile();
    let rdma_available = std::path::Path::new("/sys/class/infiniband").exists();
    let link = detect_best_link(rdma_available);
    NodeCapability {
        node_id,
        hostname,
        backend,
        chip,
        vram_bytes,
        mem_bw_gbps,
        rpc_port,
        http_port,
        link,
        rdma_available,
    }
}

fn detect_best_link(rdma: bool) -> LinkKind {
    if rdma {
        return LinkKind::Rdma;
    }
    if let Ok(v) = std::env::var("RAD_CLUSTER_LINK") {
        return match v.to_ascii_lowercase().as_str() {
            "rdma" => LinkKind::Rdma,
            "tb5" => LinkKind::Thunderbolt5,
            "tb4" => LinkKind::Thunderbolt4,
            "10g" | "10gbe" => LinkKind::Ethernet10G,
            _ => LinkKind::Ethernet1G,
        };
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = std::process::Command::new("ifconfig").arg("-l").output() {
            let s = String::from_utf8_lossy(&out.stdout);
            if s.contains("bridge0") {
                return LinkKind::Thunderbolt4;
            }
        }
    }
    LinkKind::Ethernet10G
}

fn probe_hardware_profile() -> (String, String, u64, f64) {
    if let Ok(bw_s) = std::env::var("RAD_CLUSTER_BW_GBPS") {
        if let Ok(bw) = bw_s.parse::<f64>() {
            let vram = std::env::var("RAD_CLUSTER_VRAM_GB")
                .ok()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(64)
                * 1024
                * 1024
                * 1024;
            return ("override".to_string(), "custom".to_string(), vram, bw.max(10.0));
        }
    }
    #[cfg(target_os = "macos")]
    {
        let chip = std::process::Command::new("sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|| "Apple Silicon".to_string());
        let mem = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(64 * 1024 * 1024 * 1024);
        let bw = if chip.contains("M5 Max") {
            614.0
        } else if chip.contains("M4 Max") || chip.contains("M3 Max") {
            546.0
        } else if chip.contains("Ultra") {
            819.0
        } else if chip.contains("M4 Pro") || chip.contains("M5 Pro") {
            273.0
        } else if chip.contains("Pro") {
            200.0
        } else {
            120.0
        };
        return ("metal".to_string(), chip, (mem * 3) / 4, bw);
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(out) = std::process::Command::new("nvidia-smi")
            .args(["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
            .output()
        {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout);
                if let Some(line) = s.lines().next() {
                    let parts: Vec<&str> = line.split(',').map(|x| x.trim()).collect();
                    let name = parts.first().copied().unwrap_or("NVIDIA GPU").to_string();
                    let vram_mb = parts.get(1).and_then(|x| x.parse::<u64>().ok()).unwrap_or(128 * 1024);
                    let bw = if name.contains("GB10") {
                        273.0
                    } else if name.contains("5090") {
                        1792.0
                    } else if name.contains("4090") {
                        1008.0
                    } else {
                        500.0
                    };
                    return ("cuda".to_string(), name, vram_mb * 1024 * 1024, bw);
                }
            }
        }
        if std::path::Path::new("/opt/rocm").exists() {
            return ("rocm".to_string(), "AMD RDNA4 R9700".to_string(), 32 * 1024 * 1024 * 1024, 640.0);
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let bw = microbench_host_bw();
        ("cpu".to_string(), std::env::consts::ARCH.to_string(), 32 * 1024 * 1024 * 1024, bw)
    }
}

pub fn microbench_host_bw() -> f64 {
    let n = 8 * 1024 * 1024usize;
    let src = vec![1.5f32; n];
    let mut dst = vec![0.0f32; n];
    let t0 = Instant::now();
    for _ in 0..4 {
        dst.copy_from_slice(&src);
    }
    let dt = t0.elapsed().as_secs_f64().max(1e-6);
    std::hint::black_box(dst[0]);
    let bytes = (n * 4 * 2 * 4) as f64;
    (bytes / dt) / 1e9
}

pub fn encode_beacon(cap: &NodeCapability) -> Vec<u8> {
    let json = serde_json::to_vec(cap).unwrap_or_default();
    let mut out = Vec::with_capacity(4 + json.len());
    out.extend_from_slice(BEACON_MAGIC);
    out.extend_from_slice(&json);
    out
}

pub fn decode_beacon(pkt: &[u8]) -> Option<NodeCapability> {
    if pkt.len() < 6 || &pkt[0..4] != BEACON_MAGIC {
        return None;
    }
    serde_json::from_slice(&pkt[4..]).ok()
}

pub fn spawn_discovery(
    local: NodeCapability,
    disc_port: u16,
    peers: Arc<Mutex<Vec<PeerInfo>>>,
    stop: Arc<std::sync::atomic::AtomicBool>,
) -> std::io::Result<()> {
    let sock = UdpSocket::bind(SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), disc_port))
        .or_else(|_| UdpSocket::bind(SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0)))?;
    let _ = sock.set_broadcast(true);
    let _ = sock.join_multicast_v4(&MULTICAST_ADDR, &Ipv4Addr::UNSPECIFIED);
    let _ = sock.set_read_timeout(Some(Duration::from_millis(150)));
    let payload = encode_beacon(&local);
    let mcast_dst = SocketAddr::new(IpAddr::V4(MULTICAST_ADDR), disc_port);
    let bcast_dst = SocketAddr::new(IpAddr::V4(Ipv4Addr::BROADCAST), disc_port);
    std::thread::spawn(move || {
        let mut buf = [0u8; 4096];
        let mut last_tx = Instant::now() - Duration::from_secs(10);
        while !stop.load(std::sync::atomic::Ordering::Relaxed) {
            if last_tx.elapsed() >= Duration::from_millis(500) {
                let _ = sock.send_to(&payload, mcast_dst);
                let _ = sock.send_to(&payload, bcast_dst);
                last_tx = Instant::now();
            }
            if let Ok((n, from)) = sock.recv_from(&mut buf) {
                if let Some(cap) = decode_beacon(&buf[..n]) {
                    if cap.node_id == local.node_id {
                        continue;
                    }
                    let peer_addr = SocketAddr::new(from.ip(), cap.rpc_port);
                    let mut guard = peers.lock().unwrap();
                    if let Some(existing) = guard.iter_mut().find(|p| p.cap.node_id == cap.node_id) {
                        existing.cap = cap;
                        existing.addr = peer_addr;
                        existing.last_seen_ms = now_ms();
                    } else {
                        let est_gbps = cap.link.est_bandwidth_gbps().min(local.link.est_bandwidth_gbps());
                        guard.push(PeerInfo {
                            cap,
                            addr: peer_addr,
                            rtt_us: 150.0,
                            link_gbps: est_gbps,
                            last_seen_ms: now_ms(),
                        });
                    }
                }
            }
        }
    });
    Ok(())
}
