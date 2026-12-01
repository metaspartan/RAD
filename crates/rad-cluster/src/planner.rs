use serde::{Deserialize, Serialize};
use crate::discovery::{NodeCapability, PeerInfo};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ParallelMode {
    HatTp,
    Pipeline,
    SingleNode,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeShard {
    pub node_id: String,
    pub hostname: String,
    pub rank: usize,
    pub mem_bw_gbps: f64,
    pub weight_fraction: f64,
    pub q_head_start: usize,
    pub q_head_count: usize,
    pub kv_head_start: usize,
    pub kv_head_count: usize,
    pub ff_col_start: usize,
    pub ff_col_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterPlan {
    pub mode: ParallelMode,
    pub world_size: usize,
    pub total_bw_gbps: f64,
    pub effective_bw_gbps: f64,
    pub speedup_vs_fastest: f64,
    pub speedup_vs_uniform_tp: f64,
    pub avg_rtt_us: f64,
    pub codec: String,
    pub shards: Vec<NodeShard>,
}

pub fn build_hat_tp_plan(
    local: &NodeCapability,
    peers: &[PeerInfo],
    n_head: usize,
    n_head_kv: usize,
    n_ff: usize,
    n_layer: usize,
    n_embd: usize,
    model_bytes: u64,
) -> ClusterPlan {
    let mut nodes: Vec<(String, String, f64, f64, f64)> = Vec::with_capacity(1 + peers.len());
    nodes.push((
        local.node_id.clone(),
        local.hostname.clone(),
        local.mem_bw_gbps.max(10.0),
        0.0,
        local.link.est_bandwidth_gbps(),
    ));
    for p in peers {
        nodes.push((
            p.cap.node_id.clone(),
            p.cap.hostname.clone(),
            p.cap.mem_bw_gbps.max(10.0),
            p.rtt_us.max(5.0),
            p.link_gbps.max(0.5),
        ));
    }
    nodes.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));

    let world_size = nodes.len();
    let total_bw: f64 = nodes.iter().map(|n| n.2).sum();
    let max_bw = nodes.iter().map(|n| n.2).fold(10.0f64, f64::max);
    let min_bw = nodes.iter().map(|n| n.2).fold(f64::MAX, f64::min);
    let avg_rtt_us = if peers.is_empty() {
        0.0
    } else {
        peers.iter().map(|p| p.rtt_us).sum::<f64>() / peers.len() as f64
    };
    let min_link_gbps = nodes.iter().map(|n| n.4).fold(200.0f64, f64::min);

    let gqa_ratio = (n_head / n_head_kv.max(1)).max(1);
    let kv_counts = allocate_proportional(n_head_kv.max(1), &nodes.iter().map(|n| n.2).collect::<Vec<_>>(), 1);
    let ff_counts = allocate_proportional(n_ff.max(256), &nodes.iter().map(|n| n.2).collect::<Vec<_>>(), 32);

    let mut shards = Vec::with_capacity(world_size);
    let mut kv_cur = 0usize;
    let mut ff_cur = 0usize;
    for (rank, (nid, host, bw, _, _)) in nodes.iter().enumerate() {
        let kvc = kv_counts[rank];
        let qc = kvc * gqa_ratio;
        let ffc = ff_counts[rank];
        shards.push(NodeShard {
            node_id: nid.clone(),
            hostname: host.clone(),
            rank,
            mem_bw_gbps: *bw,
            weight_fraction: *bw / total_bw,
            q_head_start: kv_cur * gqa_ratio,
            q_head_count: qc,
            kv_head_start: kv_cur,
            kv_head_count: kvc,
            ff_col_start: ff_cur,
            ff_col_count: ffc,
        });
        kv_cur += kvc;
        ff_cur += ffc;
    }

    let codec = if min_link_gbps >= 40.0 { "fp16" } else { "q8-delta" }.to_string();
    let bytes_per_elem = if codec == "fp16" { 2.0 } else { 1.0625 };
    let msg_bytes = (n_embd as f64) * bytes_per_elem;
    let comm_per_layer_s = if world_size <= 1 {
        0.0
    } else {
        2.0 * (avg_rtt_us * 1e-6 + msg_bytes / (min_link_gbps * 1e9 / 8.0))
    };
    let total_comm_s = comm_per_layer_s * (n_layer as f64);
    let hat_compute_s = (model_bytes as f64) / (total_bw * 1e9);
    let single_s = (model_bytes as f64) / (max_bw * 1e9);
    let uniform_compute_s = ((model_bytes as f64) / (world_size as f64)) / (min_bw * 1e9);
    let hat_total_s = hat_compute_s + total_comm_s;
    let uniform_total_s = uniform_compute_s + total_comm_s * (4.0 / bytes_per_elem);
    let pp_total_s = ((model_bytes as f64) / (total_bw * 1e9)) * (world_size as f64)
        + (world_size.saturating_sub(1) as f64) * (avg_rtt_us * 1e-6);

    let mode = if world_size <= 1 {
        ParallelMode::SingleNode
    } else if hat_total_s <= pp_total_s || avg_rtt_us <= 600.0 {
        ParallelMode::HatTp
    } else {
        ParallelMode::Pipeline
    };

    let effective_bw_gbps = if hat_total_s > 0.0 {
        (model_bytes as f64 / hat_total_s) / 1e9
    } else {
        max_bw
    };

    ClusterPlan {
        mode,
        world_size,
        total_bw_gbps: total_bw,
        effective_bw_gbps,
        speedup_vs_fastest: single_s / hat_total_s.max(1e-9),
        speedup_vs_uniform_tp: uniform_total_s / hat_total_s.max(1e-9),
        avg_rtt_us,
        codec,
        shards,
    }
}

fn allocate_proportional(total: usize, weights: &[f64], align: usize) -> Vec<usize> {
    let n = weights.len().max(1);
    let units = (total / align.max(1)).max(n);
    let sum_w: f64 = weights.iter().sum::<f64>().max(1e-9);
    let mut alloc = vec![0usize; n];
    let mut rems = Vec::with_capacity(n);
    let mut used = 0usize;
    for (i, &w) in weights.iter().enumerate() {
        let exact = (w / sum_w) * (units as f64);
        let base = (exact.floor() as usize).max(1);
        alloc[i] = base;
        used += base;
        rems.push((exact - exact.floor(), i));
    }
    while used > units {
        if let Some((idx, _)) = alloc.iter().enumerate().filter(|&(_, &v)| v > 1).max_by_key(|&(_, &v)| v) {
            alloc[idx] -= 1;
            used -= 1;
        } else {
            break;
        }
    }
    rems.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut ri = 0usize;
    while used < units {
        let idx = rems[ri % n].1;
        alloc[idx] += 1;
        used += 1;
        ri += 1;
    }
    alloc.into_iter().map(|u| u * align).collect()
}
