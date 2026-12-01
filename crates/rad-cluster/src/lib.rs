pub mod comm;
pub mod discovery;
pub mod planner;
pub mod rdma;

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
pub use comm::{
    allreduce_group, ClusterRpcHandler, NoopHandler, PeerChannel, PpForwardResp, ReduceCodec,
    ShardLoadReq, ShardLoadResp, TpForwardReq, WorkerLink,
};
pub use discovery::{
    detect_local_capability, spawn_discovery, LinkKind, NodeCapability, PeerInfo,
    DEFAULT_DISCOVERY_PORT, DEFAULT_RPC_PORT,
};
pub use planner::{allocate_proportional, build_hat_tp_plan, ClusterPlan, NodeShard, ParallelMode};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterBenchReport {
    pub local: NodeCapability,
    pub peers: Vec<PeerInfo>,
    pub plan: ClusterPlan,
    pub dim: usize,
    pub layers: usize,
    pub fp32_us_per_allreduce: f64,
    pub fp16_us_per_allreduce: f64,
    pub q8_us_per_allreduce: f64,
    pub q8_wire_ratio: f64,
    pub est_decode_tok_s_hat_tp: f64,
    pub est_decode_tok_s_single: f64,
    pub est_decode_tok_s_exo_pp: f64,
}

pub struct ClusterRuntime {
    pub local: NodeCapability,
    pub peers: Arc<Mutex<Vec<PeerInfo>>>,
    stop: Arc<AtomicBool>,
}

impl ClusterRuntime {
    pub fn start(rpc_port: u16, disc_port: u16, http_port: u16, explicit_joins: &[String]) -> Result<Self> {
        Self::start_with_handler(rpc_port, disc_port, http_port, explicit_joins, Arc::new(NoopHandler))
    }

    pub fn start_with_handler(
        rpc_port: u16,
        disc_port: u16,
        http_port: u16,
        explicit_joins: &[String],
        handler: Arc<dyn ClusterRpcHandler>,
    ) -> Result<Self> {
        let mut local = detect_local_capability(rpc_port, http_port);
        let stop = Arc::new(AtomicBool::new(false));
        let actual_port = comm::spawn_rpc_server_with_handler(rpc_port, local.clone(), handler, Arc::clone(&stop))?;
        local.rpc_port = actual_port;
        let peers: Arc<Mutex<Vec<PeerInfo>>> = Arc::new(Mutex::new(Vec::new()));
        let _ = spawn_discovery(local.clone(), disc_port, Arc::clone(&peers), Arc::clone(&stop));

        for join in explicit_joins {
            let parsed = join.parse::<SocketAddr>().or_else(|_| {
                std::net::ToSocketAddrs::to_socket_addrs(join.as_str())
                    .ok()
                    .and_then(|mut it| it.next())
                    .ok_or_else(|| anyhow::anyhow!("invalid peer address '{join}'"))
            });
            match parsed {
                Ok(addr) => {
                    let mut last_err = None;
                    for attempt in 0..3 {
                        match PeerChannel::connect(addr, &local) {
                            Ok((ch, rtt_us)) => {
                                let est_gbps = ch.cap.link.est_bandwidth_gbps().min(local.link.est_bandwidth_gbps());
                                let mut g = peers.lock().unwrap();
                                if !g.iter().any(|p| p.cap.node_id == ch.cap.node_id || p.addr == addr) {
                                    g.push(PeerInfo {
                                        cap: ch.cap,
                                        addr,
                                        rtt_us,
                                        link_gbps: est_gbps,
                                        last_seen_ms: discovery::now_ms(),
                                    });
                                }
                                last_err = None;
                                break;
                            }
                            Err(e) => {
                                last_err = Some(e);
                                if attempt < 2 {
                                    std::thread::sleep(Duration::from_millis(250));
                                }
                            }
                        }
                    }
                    if let Some(e) = last_err {
                        eprintln!("rad cluster warning: failed to join {addr}: {e:#}");
                    }
                }
                Err(e) => eprintln!("rad cluster warning: {e:#}"),
            }
        }
        Ok(Self { local, peers, stop })
    }

    pub fn snapshot_peers(&self) -> Vec<PeerInfo> {
        self.peers.lock().unwrap().clone()
    }

    pub fn wait_for_discovery(&self, wait_ms: u64) -> Vec<PeerInfo> {
        let deadline = Instant::now() + Duration::from_millis(wait_ms);
        while Instant::now() < deadline {
            if !self.peers.lock().unwrap().is_empty() {
                std::thread::sleep(Duration::from_millis(250));
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        self.snapshot_peers()
    }

    pub fn connect_all_peers(&self) -> (Vec<PeerInfo>, Vec<PeerChannel>) {
        let mut peers = self.snapshot_peers();
        let mut connected_peers = Vec::new();
        let mut channels = Vec::new();
        for mut p in peers.drain(..) {
            match PeerChannel::connect(p.addr, &self.local) {
                Ok((ch, rtt_us)) => {
                    p.rtt_us = rtt_us;
                    p.cap = ch.cap.clone();
                    connected_peers.push(p);
                    channels.push(ch);
                }
                Err(e) => {
                    eprintln!("rad cluster warning: skipping unreachable peer {}: {e:#}", p.addr);
                }
            }
        }
        (connected_peers, channels)
    }

    pub fn benchmark_collectives(
        &self,
        dim: usize,
        layers: usize,
        model_gb: f64,
    ) -> Result<ClusterBenchReport> {
        let (mut peers, mut channels) = self.connect_all_peers();
        let iters = (layers * 2).max(24);
        let bench_codec = |chans: &mut [PeerChannel], codec: ReduceCodec| -> Result<(f64, usize)> {
            if chans.is_empty() {
                return Ok((0.0, 0));
            }
            if chans.len() == 1 && chans[0].has_rdma() {
                if let Ok(res) = chans[0].bench_rdma_allreduce(dim, iters, codec) {
                    return Ok(res);
                }
            }
            let wire = comm::codec_wire_len(codec, dim);
            let mut buf = vec![0.5f32; dim];
            let mut partials: Vec<Vec<f32>> = vec![vec![0.5f32; dim]; chans.len()];
            let run_round = |chans: &mut [PeerChannel],
                             buf: &mut [f32],
                             partials: &mut [Vec<f32>],
                             tag: u32|
             -> Result<()> {
                if chans.len() == 1 {
                    chans[0].allreduce_sum(buf, tag, codec)?;
                    return Ok(());
                }
                std::thread::scope(|s| -> Result<()> {
                    let mut handles = Vec::with_capacity(chans.len());
                    for (c, b) in chans.iter_mut().zip(partials.iter_mut()) {
                        handles.push(s.spawn(move || c.allreduce_sum(b, tag, codec)));
                    }
                    for h in handles {
                        h.join().map_err(|_| anyhow::anyhow!("allreduce worker panicked"))??;
                    }
                    Ok(())
                })
            };
            for i in 0..8u32 {
                run_round(chans, &mut buf, &mut partials, i)?;
            }
            let t0 = Instant::now();
            for i in 0..iters as u32 {
                run_round(chans, &mut buf, &mut partials, i)?;
            }
            Ok(((t0.elapsed().as_secs_f64() * 1e6) / (iters as f64), wire))
        };

        let (fp32_us, w32) = bench_codec(&mut channels, ReduceCodec::F32)?;
        let (fp16_us, _w16) = bench_codec(&mut channels, ReduceCodec::F16)?;
        let (q8_us, w8) = bench_codec(&mut channels, ReduceCodec::Q8Block32)?;

        if !channels.is_empty() && fp32_us > 0.0 {
            let meas_gbps = ((w32 as f64 * 2.0 * 8.0) / (fp32_us * 1e-6)) / 1e9;
            for p in &mut peers {
                p.link_gbps = meas_gbps.max(0.5);
            }
        }

        let model_bytes = (model_gb * 1e9) as u64;
        let plan = build_hat_tp_plan(&self.local, &peers, 32, 8, dim * 3, layers, dim, model_bytes);
        let best_comm_s = (q8_us.min(fp16_us.max(1e-9)) * 1e-6) * (layers as f64 * 2.0);
        let hat_compute_s = (model_bytes as f64) / (plan.total_bw_gbps * 1e9);
        let single_s = (model_bytes as f64) / (self.local.mem_bw_gbps.max(10.0) * 1e9);
        let pp_s = hat_compute_s * (plan.world_size as f64)
            + (plan.world_size.saturating_sub(1) as f64) * (plan.avg_rtt_us * 1e-6);

        Ok(ClusterBenchReport {
            local: self.local.clone(),
            peers,
            plan,
            dim,
            layers,
            fp32_us_per_allreduce: fp32_us,
            fp16_us_per_allreduce: fp16_us,
            q8_us_per_allreduce: q8_us,
            q8_wire_ratio: if w8 > 0 { w32 as f64 / w8 as f64 } else { 3.76 },
            est_decode_tok_s_hat_tp: 1.0 / (hat_compute_s + best_comm_s).max(1e-9),
            est_decode_tok_s_single: 1.0 / single_s.max(1e-9),
            est_decode_tok_s_exo_pp: 1.0 / pp_s.max(1e-9),
        })
    }
}

impl Drop for ClusterRuntime {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hat_tp_plan_and_q8_allreduce_roundtrip() {
        let m5 = NodeCapability {
            node_id: "m5max".into(),
            hostname: "m5max".into(),
            backend: "metal".into(),
            chip: "Apple M5 Max".into(),
            vram_bytes: 96 * 1024 * 1024 * 1024,
            mem_bw_gbps: 614.0,
            rpc_port: 6735,
            http_port: 6733,
            link: LinkKind::Thunderbolt5,
            rdma_available: false,
        };
        let m4 = PeerInfo {
            cap: NodeCapability {
                node_id: "m4pro".into(),
                hostname: "m4pro".into(),
                backend: "metal".into(),
                chip: "Apple M4 Pro".into(),
                vram_bytes: 48 * 1024 * 1024 * 1024,
                mem_bw_gbps: 273.0,
                rpc_port: 6735,
                http_port: 6733,
                link: LinkKind::Thunderbolt5,
                rdma_available: false,
            },
            addr: "127.0.0.1:6735".parse().unwrap(),
            rtt_us: 65.0,
            link_gbps: 80.0,
            last_seen_ms: 0,
        };
        let plan = build_hat_tp_plan(&m5, &[m4], 64, 8, 12288, 60, 4096, 18_000_000_000);
        assert_eq!(plan.mode, ParallelMode::HatTp);
        assert_eq!(plan.world_size, 2);
        assert!(plan.shards[0].kv_head_count > plan.shards[1].kv_head_count);
        assert_eq!(plan.shards[0].kv_head_count + plan.shards[1].kv_head_count, 8);
        assert_eq!(plan.shards[0].ff_col_count + plan.shards[1].ff_col_count, 12288);
        assert_eq!(plan.shards[0].layer_start, 0);
        assert_eq!(plan.shards[1].layer_end, 60);
        assert!(plan.speedup_vs_uniform_tp > 1.3);

        let src: Vec<f32> = (0..4096).map(|i| ((i as f32 * 0.037).sin()) * 3.5).collect();
        let enc = comm::encode_q8_block32(&src);
        let dec = comm::decode_q8_block32(&enc).unwrap();
        assert!(enc.len() * 3 < src.len() * 4);
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (&a, &b) in src.iter().zip(dec.iter()) {
            let d = (a - b) as f64;
            num += d * d;
            den += (a as f64) * (a as f64);
        }
        let rel_rmse = (num / den).sqrt();
        assert!(rel_rmse < 0.01, "rel_rmse={rel_rmse}");
    }

    #[test]
    fn loopback_cluster_allreduce() {
        let stop = Arc::new(AtomicBool::new(false));
        let local = detect_local_capability(0, 6733);
        let port = comm::spawn_rpc_server(0, local.clone(), Arc::clone(&stop)).unwrap();
        let addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
        let (mut ch, rtt) = PeerChannel::connect(addr, &local).unwrap();
        assert!(rtt > 0.0);
        let mut v = vec![1.0f32; 2048];
        let bytes = ch.allreduce_sum(&mut v, 1, ReduceCodec::Q8Block32).unwrap();
        assert!(bytes < 2048 * 2);
        assert!((v[0] - 1.25).abs() < 0.03);
        stop.store(true, Ordering::Relaxed);
    }

    #[test]
    fn proportional_edge_cases() {
        let a = allocate_proportional(2, &[614.0, 273.0, 273.0], 1);
        assert_eq!(a.iter().sum::<usize>(), 2);
        let b = allocate_proportional(8192, &[640.0, 614.0, 273.0], 64);
        assert_eq!(b.iter().sum::<usize>(), 8192);
        assert!(b.iter().all(|&x| x % 64 == 0 && x > 0));
    }
}
