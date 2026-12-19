use crate::device::{BlackholeBoard, BlackholeSpec};
use crate::ops::DualBlackholeMesh;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Tp2LinkKind {
    Ethernet400GbE { active_ports: usize, link_gbps: f64 },
    PcieGen5P2p { link_gbps: f64 },
    HostStagedFallback { link_gbps: f64 },
}

impl Tp2LinkKind {
    pub fn link_bandwidth_gbs(self) -> f64 {
        match self {
            Tp2LinkKind::Ethernet400GbE { active_ports, link_gbps } => {
                (active_ports.max(1) as f64) * link_gbps / 8.0
            }
            Tp2LinkKind::PcieGen5P2p { link_gbps } | Tp2LinkKind::HostStagedFallback { link_gbps } => {
                link_gbps / 8.0
            }
        }
    }

    pub fn base_hop_latency_us(self) -> f64 {
        match self {
            Tp2LinkKind::Ethernet400GbE { .. } => 2.2,
            Tp2LinkKind::PcieGen5P2p { .. } => 3.5,
            Tp2LinkKind::HostStagedFallback { .. } => 12.0,
        }
    }

    pub fn estimate_1hop_us(self, payload_bytes: usize) -> f64 {
        let bw_bytes_per_us = self.link_bandwidth_gbs() * 1000.0;
        self.base_hop_latency_us() + (payload_bytes as f64) / bw_bytes_per_us.max(1.0)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Tp2Topology {
    pub dev0: i32,
    pub dev1: i32,
    pub board: BlackholeBoard,
    pub combined_tensix_cores: usize,
    pub combined_sram_bytes: u64,
    pub combined_gddr6_bytes: u64,
    pub link: Tp2LinkKind,
    pub fabric_edm_enabled: bool,
    pub estimated_draft_sync_us: f64,
}

impl Tp2Topology {
    pub fn p150a_dual_eth(active_ports: usize) -> Self {
        let spec: BlackholeSpec = BlackholeBoard::P150a.spec();
        let link = Tp2LinkKind::Ethernet400GbE {
            active_ports: active_ports.max(1),
            link_gbps: 400.0,
        };
        let sync_us = link.estimate_1hop_us(16 * 1024);
        Self {
            dev0: 0,
            dev1: 1,
            board: BlackholeBoard::P150a,
            combined_tensix_cores: spec.tensix_cores_per_asic * 2,
            combined_sram_bytes: spec.sram_bytes * 2,
            combined_gddr6_bytes: spec.gddr6_bytes_per_asic * 2,
            link,
            fabric_edm_enabled: true,
            estimated_draft_sync_us: sync_us,
        }
    }

    pub fn p150a_dual_pcie_p2p() -> Self {
        let spec: BlackholeSpec = BlackholeBoard::P150a.spec();
        let link = Tp2LinkKind::PcieGen5P2p { link_gbps: 512.0 };
        let sync_us = link.estimate_1hop_us(16 * 1024);
        Self {
            dev0: 0,
            dev1: 1,
            board: BlackholeBoard::P150a,
            combined_tensix_cores: spec.tensix_cores_per_asic * 2,
            combined_sram_bytes: spec.sram_bytes * 2,
            combined_gddr6_bytes: spec.gddr6_bytes_per_asic * 2,
            link,
            fabric_edm_enabled: false,
            estimated_draft_sync_us: sync_us,
        }
    }
}

pub fn probe_tp2_topology(dev0: i32, dev1: i32, board: BlackholeBoard) -> Tp2Topology {
    let spec = board.spec();
    let eth_sys_path = Path::new("/sys/class/tenstorrent/tenstorrent!0/tt_eth_active_links");
    let link = if let Ok(raw) = std::fs::read_to_string(eth_sys_path) {
        let ports = raw.trim().parse::<usize>().unwrap_or(0);
        if ports > 0 {
            Tp2LinkKind::Ethernet400GbE {
                active_ports: ports,
                link_gbps: 400.0,
            }
        } else {
            Tp2LinkKind::PcieGen5P2p { link_gbps: 512.0 }
        }
    } else if Path::new("/dev/tenstorrent/0").exists() && Path::new("/dev/tenstorrent/1").exists() {
        Tp2LinkKind::PcieGen5P2p { link_gbps: 512.0 }
    } else {
        Tp2LinkKind::Ethernet400GbE {
            active_ports: spec.eth_ports.min(2).max(1),
            link_gbps: 400.0,
        }
    };
    let fabric_edm_enabled = matches!(link, Tp2LinkKind::Ethernet400GbE { .. });
    let estimated_draft_sync_us = link.estimate_1hop_us(16 * 1024);
    Tp2Topology {
        dev0,
        dev1,
        board,
        combined_tensix_cores: spec.tensix_cores_per_asic * 2,
        combined_sram_bytes: spec.sram_bytes * 2,
        combined_gddr6_bytes: spec.gddr6_bytes_per_asic * 2,
        link,
        fabric_edm_enabled,
        estimated_draft_sync_us,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tp2DraftSyncResult {
    pub chip0_tokens: Vec<i32>,
    pub chip1_tokens: Vec<i32>,
    pub reduced_logits: Vec<f32>,
    pub estimated_sync_us: f64,
}

pub struct Tp2Collectives {
    pub topology: Tp2Topology,
}

impl Tp2Collectives {
    pub fn new(topology: Tp2Topology) -> Self {
        Self { topology }
    }

    pub fn p150a_pair() -> Self {
        Self {
            topology: probe_tp2_topology(0, 1, BlackholeBoard::P150a),
        }
    }

    pub fn all_reduce_sum(&self, chip0: &mut [f32], chip1: &mut [f32]) {
        DualBlackholeMesh::ring_allreduce_sum_devs(self.topology.dev0, self.topology.dev1, chip0, chip1);
    }

    pub fn reduce_scatter_sum(&self, in0: &[f32], in1: &[f32]) -> (Vec<f32>, Vec<f32>) {
        DualBlackholeMesh::reduce_scatter_sum_devs(self.topology.dev0, self.topology.dev1, in0, in1)
    }

    pub fn all_gather(&self, shard0: &[f32], shard1: &[f32]) -> (Vec<f32>, Vec<f32>) {
        DualBlackholeMesh::all_gather_devs(self.topology.dev0, self.topology.dev1, shard0, shard1)
    }

    pub fn broadcast_from_chip0(&self, src0: &[f32]) -> Vec<f32> {
        DualBlackholeMesh::broadcast_devs(self.topology.dev0, self.topology.dev1, src0)
    }

    pub fn dstreamer_l1_draft_sync(
        &self,
        logits_chip0: &mut [f32],
        logits_chip1: &mut [f32],
        n_spec: usize,
        vocab_or_cand: usize,
    ) -> Tp2DraftSyncResult {
        let (toks0, toks1) = DualBlackholeMesh::dstreamer_draft_sync_devs(
            self.topology.dev0,
            self.topology.dev1,
            logits_chip0,
            logits_chip1,
            n_spec,
            vocab_or_cand,
        );
        let payload_bytes = n_spec * vocab_or_cand * std::mem::size_of::<u16>();
        let estimated_sync_us = self.topology.link.estimate_1hop_us(payload_bytes);
        Tp2DraftSyncResult {
            chip0_tokens: toks0,
            chip1_tokens: toks1,
            reduced_logits: logits_chip0.to_vec(),
            estimated_sync_us,
        }
    }
}
