pub mod comm;
pub mod discovery;
pub mod planner;

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
pub use comm::{PeerChannel, ReduceCodec};
pub use discovery::{
    detect_local_capability, spawn_discovery, LinkKind, NodeCapability, PeerInfo,
    DEFAULT_DISCOVERY_PORT, DEFAULT_RPC_PORT,
};
pub use planner::{build_hat_tp_plan, ClusterPlan, NodeShard, ParallelMode};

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
        let mut local = detect_local_capability(rpc_port, http_port);
        let stop = Arc::new(AtomicBool::new(false));
        let actual_port = comm::spawn_rpc_server(rpc_port, local.clone(), Arc::clone(&stop))?;
        local.rpc_port = actual_port;
        let peers: Arc<Mutex<Vec<PeerInfo>>> = Arc::new(Mutex::new(Vec::new()));
        let _ = spawn_discovery(local.clone(), disc_port, Arc::clone(&peers), Arc::clone(&stop));

        for join in explicit_joins {
            if let Ok(addr) = join.parse::<SocketAddr>() {
                if let Ok((ch, rtt_us)) = PeerChannel::connect(addr, &local) {
                    let est_gbps = ch.cap.link.est_bandwidth_gbps().min(local.link.est_bandwidth_gbps());
                    let mut g = peers.lock().unwrap();
                    if !g.iter().any(|p| p.cap.node_id == ch.cap.node_id) {
                        g.push(PeerInfo {
                            cap: ch.cap,
                            addr,
                            rtt_us,
                            link_gbps: est_gbps,
                            last_seen_ms: discovery::now_ms(),
                        });
                    }
                }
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
                std::thread::sleep(Duration::from_millis(200));
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        self.snapshot_peers()
    }

    pub fn benchmark_collectives(
        &self,
        dim: usize,
        layers: usize,
        model_gb: f64,
    ) -> Result<ClusterBenchReport> {
        let mut peers = self.snapshot_peers();
        let mut channels = Vec::new();
        for p in &mut peers {
            if let Ok((ch, rtt_us)) = PeerChannel::connect(p.addr, &self.local) {
                p.rtt_us = rtt_us;
                channels.push(ch);
            }
        }
        let iters = (layers * 2).max(16);
        let bench_codec = |chans: &mut [PeerChannel], codec: ReduceCodec| -> Result<(f64, usize)> {
            if chans.is_empty() {
                return Ok((0.0, 0));
            }
            let wire = match codec {
                ReduceCodec::F32 => comm::encode_f32_vec(&vec![0.5f32; dim]).len(),
                ReduceCodec::F16 => comm::encode_f16_vec(&vec![0.5f32; dim]).len(),
                ReduceCodec::Q8Block32 => comm::encode_q8_block32(&vec![0.5f32; dim]).len(),
            };
            let run_round = |chans: &mut [PeerChannel], tag: u32| -> Result<()> {
                let mut partials: Vec<Vec<f32>> = vec![vec![0.5f32; dim]; chans.len()];
                std::thread::scope(|s| -> Result<()> {
                    let mut handles = Vec::with_capacity(chans.len());
                    for (c, buf) in chans.iter_mut().zip(partials.iter_mut()) {
                        handles.push(s.spawn(move || c.allreduce_sum(buf, tag, codec)));
                    }
                    for h in handles {
                        h.join().map_err(|_| anyhow::anyhow!("allreduce worker panicked"))??;
                    }
                    Ok(())
                })
            };
            for i in 0..4u32 {
                run_round(chans, i)?;
            }
            let t0 = Instant::now();
            for i in 0..iters as u32 {
                run_round(chans, i)?;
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
}
