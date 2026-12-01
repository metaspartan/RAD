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
    pub conv_start: usize,
    pub conv_count: usize,
    pub layer_start: usize,
    pub layer_end: usize,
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
    let local_id = local.node_id.clone();
    nodes.sort_by(|a, b| {
        if a.0 == local_id {
            std::cmp::Ordering::Less
        } else if b.0 == local_id {
            std::cmp::Ordering::Greater
        } else {
            b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal)
        }
    });

    let world_size = nodes.len();
    let bws: Vec<f64> = nodes.iter().map(|n| n.2).collect();
    let total_bw: f64 = bws.iter().sum();
    let max_bw = bws.iter().copied().fold(10.0f64, f64::max);
    let min_bw = bws.iter().copied().fold(f64::MAX, f64::min);
    let avg_rtt_us = if peers.is_empty() {
        0.0
    } else {
        peers.iter().map(|p| p.rtt_us).sum::<f64>() / peers.len() as f64
    };
    let min_link_gbps = nodes.iter().map(|n| n.4).fold(200.0f64, f64::min);

    let gqa_ratio = (n_head / n_head_kv.max(1)).max(1);
    let kv_counts = allocate_proportional(n_head_kv.max(1), &bws, 1);
    let ff_align = if n_ff >= world_size * 64 && (n_ff % 64) == 0 {
        64
    } else if n_ff >= world_size * 32 && (n_ff % 32) == 0 {
        32
    } else {
        1
    };
    let ff_counts = allocate_proportional(n_ff.max(ff_align), &bws, ff_align);
    let conv_align = if n_embd >= world_size * 64 && (n_embd % 64) == 0 {
        64
    } else if n_embd >= world_size * 32 && (n_embd % 32) == 0 {
        32
    } else {
        1
    };
    let conv_counts = allocate_proportional(n_embd.max(conv_align), &bws, conv_align);
    let layer_counts = allocate_proportional(n_layer.max(1), &bws, 1);

    let mut shards = Vec::with_capacity(world_size);
    let mut kv_cur = 0usize;
    let mut ff_cur = 0usize;
    let mut conv_cur = 0usize;
    let mut layer_cur = 0usize;
    for (rank, (nid, host, bw, _, _)) in nodes.iter().enumerate() {
        let kvc = kv_counts[rank];
        let qc = kvc * gqa_ratio;
        let ffc = ff_counts[rank];
        let cc = conv_counts[rank];
        let lc = layer_counts[rank];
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
            conv_start: conv_cur,
            conv_count: cc,
            layer_start: layer_cur,
            layer_end: layer_cur + lc,
        });
        kv_cur += kvc;
        ff_cur += ffc;
        conv_cur += cc;
        layer_cur += lc;
    }

    let codec = if min_link_gbps >= 10.0 { "fp16" } else { "q8-delta" }.to_string();
    let bytes_per_elem = if codec == "fp16" { 2.0 } else { 1.0625 };
    let msg_bytes = (n_embd as f64) * bytes_per_elem;
    let one_way_factor = if world_size == 2 { 0.65 } else { 1.0 };
    let comm_per_layer_s = if world_size <= 1 {
        0.0
    } else {
        2.0 * (avg_rtt_us * 1e-6 * one_way_factor + msg_bytes / (min_link_gbps * 1e9 / 8.0))
    };
    let total_comm_s = comm_per_layer_s * (n_layer as f64);
    let hat_compute_s = (model_bytes as f64) / (total_bw * 1e9);
    let single_s = (model_bytes as f64) / (max_bw * 1e9);
    let uniform_compute_s = ((model_bytes as f64) / (world_size as f64)) / (min_bw * 1e9);
    let hat_total_s = hat_compute_s + total_comm_s;
    let uniform_total_s = uniform_compute_s + total_comm_s * (4.0 / bytes_per_elem);
    let pp_comm_s = (world_size.saturating_sub(1) as f64)
        * (avg_rtt_us * 1e-6 * 0.5 + msg_bytes / (min_link_gbps * 1e9 / 8.0));
    let pp_total_s = single_s * (max_bw / (total_bw / world_size as f64)).min(1.15) + pp_comm_s;

    let mode = if world_size <= 1 {
        ParallelMode::SingleNode
    } else if hat_total_s <= pp_total_s {
        ParallelMode::HatTp
    } else {
        ParallelMode::Pipeline
    };

    let chosen_s = if mode == ParallelMode::HatTp { hat_total_s } else { pp_total_s };
    let effective_bw_gbps = if chosen_s > 0.0 {
        (model_bytes as f64 / chosen_s) / 1e9
    } else {
        max_bw
    };

    ClusterPlan {
        mode,
        world_size,
        total_bw_gbps: total_bw,
        effective_bw_gbps,
        speedup_vs_fastest: single_s / chosen_s.max(1e-9),
        speedup_vs_uniform_tp: uniform_total_s / hat_total_s.max(1e-9),
        avg_rtt_us,
        codec,
        shards,
    }
}

pub fn allocate_proportional(total: usize, weights: &[f64], align: usize) -> Vec<usize> {
    let n = weights.len().max(1);
    let a = align.max(1);
    let units = total / a;
    if units == 0 {
        let mut out = vec![0usize; n];
        out[0] = total;
        return out;
    }
    let sum_w: f64 = weights.iter().sum::<f64>().max(1e-9);
    let mut alloc = vec![0usize; n];
    let mut rems = Vec::with_capacity(n);
    let mut used = 0usize;
    let min_each = if units >= n { 1usize } else { 0usize };
    for (i, &w) in weights.iter().enumerate() {
        let exact = (w / sum_w) * (units as f64);
        let base = (exact.floor() as usize).max(min_each);
        alloc[i] = base;
        used += base;
        rems.push((exact - exact.floor(), i));
    }
    while used > units {
        if let Some((idx, _)) = alloc
            .iter()
            .enumerate()
            .filter(|&(_, &v)| v > min_each)
            .max_by_key(|&(_, &v)| v)
        {
            alloc[idx] -= 1;
            used -= 1;
        } else if let Some((idx, _)) = alloc.iter().enumerate().filter(|&(_, &v)| v > 0).max_by_key(|&(_, &v)| v) {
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
    alloc.into_iter().map(|u| u * a).collect()
}
