use crate::device::{BlackholeBoard, BlackholeSpec};
use crate::ops::DualBlackholeMesh;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Tp2LinkKind {
    Ethernet800GbE { active_channels: usize, channel_gbps: f64, port_mask: u8 },
    Ethernet400GbE { active_ports: usize, link_gbps: f64 },
    PcieGen5P2p { link_gbps: f64 },
    HostStagedFallback { link_gbps: f64 },
}

impl Tp2LinkKind {
    pub fn link_bandwidth_gbs(self) -> f64 {
        match self {
            Tp2LinkKind::Ethernet800GbE { active_channels, channel_gbps, .. } => {
                (active_channels.max(1) as f64) * channel_gbps / 8.0
            }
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
            Tp2LinkKind::Ethernet800GbE { .. } => 1.8,
            Tp2LinkKind::Ethernet400GbE { .. } => 2.2,
            Tp2LinkKind::PcieGen5P2p { .. } => 3.5,
            Tp2LinkKind::HostStagedFallback { .. } => 12.0,
        }
    }

    pub fn estimate_1hop_us(self, payload_bytes: usize) -> f64 {
        let bw_bytes_per_us = self.link_bandwidth_gbs() * 1000.0;
        self.base_hop_latency_us() + (payload_bytes as f64) / bw_bytes_per_us.max(1.0)
    }

    pub fn is_800g_fabric(self) -> bool {
        matches!(self, Tp2LinkKind::Ethernet800GbE { active_channels, .. } if active_channels > 0)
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

pub fn active_lanes_from_env() -> usize {
    if let Ok(raw) = std::env::var("RAD_TT_CCL_LANES") {
        if let Ok(v) = raw.trim().parse::<usize>() {
            return if v >= 8 { 8 } else if v >= 4 { 4 } else if v >= 2 { 2 } else { 4 };
        }
    }
    4
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tp2Top16Candidate {
    pub logit: f32,
    pub token_id: i32,
}

impl Tp2Topology {
    pub fn p150a_dual_800g(active_channels: usize, port_mask: u8) -> Self {
        let spec: BlackholeSpec = BlackholeBoard::P150a.spec();
        let link = Tp2LinkKind::Ethernet800GbE {
            active_channels: active_channels.max(1),
            channel_gbps: 400.0,
            port_mask: if port_mask == 0 { 0x01 } else { port_mask },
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

    pub fn p150a_dual_800g_4lane() -> Self {
        Self::p150a_dual_800g(4, 0x03)
    }

    pub fn p150a_dual_800g_8lane() -> Self {
        Self::p150a_dual_800g(8, 0x0F)
    }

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
    let native_links = crate::ops::resident::eth_link_status(dev0);
    let mut active_channels = 0usize;
    let mut port_mask = 0u8;
    for l in &native_links {
        if l.link_up != 0 {
            active_channels += 1;
            if l.port_id >= 1 && l.port_id <= 8 {
                port_mask |= 1u8 << ((l.port_id - 1) as u8);
            }
        }
    }
    let dev0_path = format!("/dev/tenstorrent/{dev0}");
    let dev1_path = format!("/dev/tenstorrent/{dev1}");
    let eth_sys_path = format!("/sys/class/tenstorrent/tenstorrent!{dev0}/tt_eth_active_links");
    let link = if active_channels > 0 {
        Tp2LinkKind::Ethernet800GbE {
            active_channels,
            channel_gbps: 400.0,
            port_mask: if port_mask == 0 { 0x01 } else { port_mask },
        }
    } else if let Ok(raw) = std::fs::read_to_string(&eth_sys_path) {
        let channels = raw.trim().parse::<usize>().unwrap_or(0);
        if channels > 0 {
            let ports = channels.div_ceil(2).min(4);
            let mask = ((1u16 << ports) - 1) as u8;
            Tp2LinkKind::Ethernet800GbE {
                active_channels: channels,
                channel_gbps: 400.0,
                port_mask: mask,
            }
        } else {
            Tp2LinkKind::PcieGen5P2p { link_gbps: 512.0 }
        }
    } else if Path::new(&dev0_path).exists() && Path::new(&dev1_path).exists() {
        Tp2LinkKind::PcieGen5P2p { link_gbps: 512.0 }
    } else {
        let lanes = active_lanes_from_env();
        let ports = lanes.div_ceil(2).min(4);
        let mask = ((1u16 << ports) - 1) as u8;
        Tp2LinkKind::Ethernet800GbE {
            active_channels: lanes,
            channel_gbps: 400.0,
            port_mask: mask,
        }
    };
    let fabric_edm_enabled = matches!(
        link,
        Tp2LinkKind::Ethernet800GbE { .. } | Tp2LinkKind::Ethernet400GbE { .. }
    );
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

    pub fn merge_vocab_top16(
        &self,
        rank0: &[Tp2Top16Candidate],
        rank1: &[Tp2Top16Candidate],
    ) -> Vec<Tp2Top16Candidate> {
        let mut merged = Vec::with_capacity(rank0.len() + rank1.len());
        merged.extend_from_slice(rank0);
        merged.extend_from_slice(rank1);
        merged.sort_by(|a, b| {
            b.logit
                .total_cmp(&a.logit)
                .then_with(|| a.token_id.cmp(&b.token_id))
        });
        merged.truncate(16);
        merged
    }

    pub fn ep2_all_to_all(&self, send0_for_r1: &[f32], send1_for_r0: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let (g0, g1) = self.all_gather(send0_for_r1, send1_for_r0);
        let half = send0_for_r1.len();
        (g0[half..].to_vec(), g1[..half].to_vec())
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

#[cfg(test)]
mod tests {
    use super::*;

    fn gemv(w: &[f32], x: &[f32], n_out: usize, n_in: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n_out];
        for r in 0..n_out {
            let mut acc = 0.0f64;
            for c in 0..n_in {
                acc += (w[r * n_in + c] as f64) * (x[c] as f64);
            }
            out[r] = acc as f32;
        }
        out
    }

    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    fn softplus(x: f32) -> f32 {
        if x > 20.0 { x } else { x.exp().ln_1p() }
    }

    fn slice_rows(src: &[f32], n_out: usize, n_in: usize, rank: usize) -> Vec<f32> {
        let half = n_out / 2;
        let start = rank * half;
        src[start * n_in..(start + half) * n_in].to_vec()
    }

    fn slice_cols(src: &[f32], n_out: usize, n_in: usize, rank: usize) -> Vec<f32> {
        let half = n_in / 2;
        let start = rank * half;
        let mut out = Vec::with_capacity(n_out * half);
        for r in 0..n_out {
            out.extend_from_slice(&src[r * n_in + start..r * n_in + start + half]);
        }
        out
    }

    #[test]
    fn ethernet_800gbe_bandwidth_and_latency() {
        let link = Tp2LinkKind::Ethernet800GbE {
            active_channels: 2,
            channel_gbps: 400.0,
            port_mask: 0x01,
        };
        assert!((link.link_bandwidth_gbs() - 100.0).abs() < 1e-6);
        assert!(link.is_800g_fabric());
        let lat_4k = link.estimate_1hop_us(4096);
        assert!(lat_4k > 1.8 && lat_4k < 2.5, "4KiB 1-hop latency={lat_4k} us");
        let topo = Tp2Topology::p150a_dual_800g(2, 0x01);
        assert!(topo.fabric_edm_enabled);
        assert!(topo.estimated_draft_sync_us < 2.5);
    }

    #[test]
    fn qwen4_tp2_gdn_gqa_moe_lm_head_numerical_parity() {
        let n_embd = 64usize;
        let x: Vec<f32> = (0..n_embd).map(|i| ((i + 1) as f32 * 0.13).sin() * 0.5).collect();

        let n_k = 16usize;
        let n_v = 32usize;
        let dh_gdn = 4usize;
        let d_conv = 4usize;
        let k_dim = n_k * dh_gdn;
        let v_dim = n_v * dh_gdn;
        let conv_dim = 2 * k_dim + v_dim;
        let wqkv: Vec<f32> = (0..conv_dim * n_embd).map(|i| ((i + 1) as f32 * 0.07).sin() * 0.2).collect();
        let wgate: Vec<f32> = (0..v_dim * n_embd).map(|i| ((i + 1) as f32 * 0.11).cos() * 0.2).collect();
        let wba: Vec<f32> = (0..2 * n_v * n_embd).map(|i| ((i + 1) as f32 * 0.17).sin() * 0.2).collect();
        let gdn_wo: Vec<f32> = (0..n_embd * v_dim).map(|i| ((i + 1) as f32 * 0.05).cos() * 0.2).collect();
        let conv_w: Vec<f32> = (0..conv_dim * d_conv).map(|i| ((i + 1) as f32 * 0.19).sin() * 0.3).collect();
        let ssm_a: Vec<f32> = (0..n_v).map(|i| -0.3 - (i as f32) * 0.01).collect();
        let ssm_dt: Vec<f32> = (0..n_v).map(|i| 0.1 + (i as f32) * 0.01).collect();
        let ssm_norm = vec![1.0f32; dh_gdn];

        let run_gdn = |wqkv_m: &[f32], wgate_m: &[f32], wba_m: &[f32], wo_m: &[f32], cw: &[f32], sa: &[f32], sdt: &[f32], nk: usize, nv: usize| -> Vec<f32> {
            let kd = nk * dh_gdn;
            let vd = nv * dh_gdn;
            let cd = 2 * kd + vd;
            let mut qkv = gemv(wqkv_m, &x, cd, n_embd);
            let z = gemv(wgate_m, &x, vd, n_embd);
            let ba = gemv(wba_m, &x, 2 * nv, n_embd);
            for c in 0..cd {
                qkv[c] = silu(qkv[c] * cw[c * d_conv + (d_conv - 1)]);
            }
            let ratio = nv / nk;
            let mut ssm_out = vec![0.0f32; vd];
            for vh in 0..nv {
                let kh = vh / ratio;
                let decay = (sa[vh] * softplus(ba[nv + vh] + sdt[vh])).exp();
                let beta = sigmoid(ba[vh]);
                let mut kq = 0.0f32;
                for d in 0..dh_gdn {
                    kq += qkv[kd + kh * dh_gdn + d] * qkv[kh * dh_gdn + d];
                }
                let mut o_h = vec![0.0f32; dh_gdn];
                let mut ss = 0.0f32;
                for d in 0..dh_gdn {
                    let v = (decay * 0.1 + beta * qkv[2 * kd + vh * dh_gdn + d]) * (1.0 + 0.01 * kq);
                    o_h[d] = v;
                    ss += v * v;
                }
                let inv_rms = 1.0 / (ss / dh_gdn as f32 + 1e-6).sqrt();
                for d in 0..dh_gdn {
                    ssm_out[vh * dh_gdn + d] = o_h[d] * inv_rms * ssm_norm[d] * silu(z[vh * dh_gdn + d]);
                }
            }
            gemv(wo_m, &ssm_out, n_embd, vd)
        };

        let gdn_ref = run_gdn(&wqkv, &wgate, &wba, &gdn_wo, &conv_w, &ssm_a, &ssm_dt, n_k, n_v);
        let slice_gdn_qkv = |src: &[f32], stride: usize, rank: usize| -> Vec<f32> {
            let kh = k_dim / 2;
            let vh = v_dim / 2;
            let mut out = Vec::with_capacity((2 * kh + vh) * stride);
            out.extend_from_slice(&src[(rank * kh) * stride..((rank + 1) * kh) * stride]);
            out.extend_from_slice(&src[(k_dim + rank * kh) * stride..(k_dim + (rank + 1) * kh) * stride]);
            out.extend_from_slice(&src[(2 * k_dim + rank * vh) * stride..(2 * k_dim + (rank + 1) * vh) * stride]);
            out
        };
        let slice_gdn_wba = |rank: usize| -> Vec<f32> {
            let vh = n_v / 2;
            let mut out = Vec::with_capacity(2 * vh * n_embd);
            out.extend_from_slice(&wba[(rank * vh) * n_embd..((rank + 1) * vh) * n_embd]);
            out.extend_from_slice(&wba[(n_v + rank * vh) * n_embd..(n_v + (rank + 1) * vh) * n_embd]);
            out
        };

        let ccl = Tp2Collectives::new(Tp2Topology::p150a_dual_800g(2, 0x01));
        let mut gdn_r0 = run_gdn(
            &slice_gdn_qkv(&wqkv, n_embd, 0),
            &slice_rows(&wgate, v_dim, n_embd, 0),
            &slice_gdn_wba(0),
            &slice_cols(&gdn_wo, n_embd, v_dim, 0),
            &slice_gdn_qkv(&conv_w, d_conv, 0),
            &ssm_a[..n_v / 2],
            &ssm_dt[..n_v / 2],
            n_k / 2,
            n_v / 2,
        );
        let mut gdn_r1 = run_gdn(
            &slice_gdn_qkv(&wqkv, n_embd, 1),
            &slice_rows(&wgate, v_dim, n_embd, 1),
            &slice_gdn_wba(1),
            &slice_cols(&gdn_wo, n_embd, v_dim, 1),
            &slice_gdn_qkv(&conv_w, d_conv, 1),
            &ssm_a[n_v / 2..],
            &ssm_dt[n_v / 2..],
            n_k / 2,
            n_v / 2,
        );
        ccl.all_reduce_sum(&mut gdn_r0, &mut gdn_r1);
        let gdn_err = gdn_ref.iter().zip(gdn_r0.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(gdn_err < 1e-4, "GDN TP=2 parity err={gdn_err}");

        let n_head = 16usize;
        let n_kv = 2usize;
        let dh = 8usize;
        let q_dim = n_head * dh;
        let kv_dim = n_kv * dh;
        let wq: Vec<f32> = (0..q_dim * n_embd).map(|i| ((i + 1) as f32 * 0.03).sin() * 0.25).collect();
        let wk: Vec<f32> = (0..kv_dim * n_embd).map(|i| ((i + 1) as f32 * 0.09).cos() * 0.25).collect();
        let wv: Vec<f32> = (0..kv_dim * n_embd).map(|i| ((i + 1) as f32 * 0.15).sin() * 0.25).collect();
        let gqa_wo: Vec<f32> = (0..n_embd * q_dim).map(|i| ((i + 1) as f32 * 0.21).cos() * 0.25).collect();

        let run_gqa = |wq_m: &[f32], wk_m: &[f32], wv_m: &[f32], wo_m: &[f32], nh: usize, nkv: usize| -> Vec<f32> {
            let q = gemv(wq_m, &x, nh * dh, n_embd);
            let k = gemv(wk_m, &x, nkv * dh, n_embd);
            let v = gemv(wv_m, &x, nkv * dh, n_embd);
            let groups = nh / nkv;
            let scale = 1.0 / (dh as f32).sqrt();
            let mut attn = vec![0.0f32; nh * dh];
            for h in 0..nh {
                let kh = h / groups;
                let mut dot = 0.0f32;
                for d in 0..dh {
                    dot += q[h * dh + d] * k[kh * dh + d];
                }
                let w = sigmoid(dot * scale);
                for d in 0..dh {
                    attn[h * dh + d] = w * v[kh * dh + d];
                }
            }
            gemv(wo_m, &attn, n_embd, nh * dh)
        };

        let gqa_ref = run_gqa(&wq, &wk, &wv, &gqa_wo, n_head, n_kv);
        let mut gqa_r0 = run_gqa(
            &slice_rows(&wq, q_dim, n_embd, 0),
            &slice_rows(&wk, kv_dim, n_embd, 0),
            &slice_rows(&wv, kv_dim, n_embd, 0),
            &slice_cols(&gqa_wo, n_embd, q_dim, 0),
            n_head / 2,
            n_kv / 2,
        );
        let mut gqa_r1 = run_gqa(
            &slice_rows(&wq, q_dim, n_embd, 1),
            &slice_rows(&wk, kv_dim, n_embd, 1),
            &slice_rows(&wv, kv_dim, n_embd, 1),
            &slice_cols(&gqa_wo, n_embd, q_dim, 1),
            n_head / 2,
            n_kv / 2,
        );
        ccl.all_reduce_sum(&mut gqa_r0, &mut gqa_r1);
        let gqa_err = gqa_ref.iter().zip(gqa_r0.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(gqa_err < 1e-4, "GQA TP=2 parity err={gqa_err}");

        let n_ff = 512usize;
        let wg: Vec<f32> = (0..n_ff * n_embd).map(|i| ((i + 1) as f32 * 0.06).sin() * 0.2).collect();
        let wu: Vec<f32> = (0..n_ff * n_embd).map(|i| ((i + 1) as f32 * 0.12).cos() * 0.2).collect();
        let wd: Vec<f32> = (0..n_embd * n_ff).map(|i| ((i + 1) as f32 * 0.18).sin() * 0.2).collect();

        let run_ffn = |wg_m: &[f32], wu_m: &[f32], wd_m: &[f32], ff: usize| -> Vec<f32> {
            let g = gemv(wg_m, &x, ff, n_embd);
            let u = gemv(wu_m, &x, ff, n_embd);
            let act: Vec<f32> = g.iter().zip(u.iter()).map(|(&gv, &uv)| silu(gv) * uv).collect();
            gemv(wd_m, &act, n_embd, ff)
        };
        let moe_ref = run_ffn(&wg, &wu, &wd, n_ff);
        let mut moe_r0 = run_ffn(
            &slice_rows(&wg, n_ff, n_embd, 0),
            &slice_rows(&wu, n_ff, n_embd, 0),
            &slice_cols(&wd, n_embd, n_ff, 0),
            n_ff / 2,
        );
        let mut moe_r1 = run_ffn(
            &slice_rows(&wg, n_ff, n_embd, 1),
            &slice_rows(&wu, n_ff, n_embd, 1),
            &slice_cols(&wd, n_embd, n_ff, 1),
            n_ff / 2,
        );
        ccl.all_reduce_sum(&mut moe_r0, &mut moe_r1);
        let moe_err = moe_ref.iter().zip(moe_r0.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(moe_err < 1e-4, "MoE TP=2 parity err={moe_err}");

        let vocab = 256usize;
        let w_lm: Vec<f32> = (0..vocab * n_embd).map(|i| ((i + 1) as f32 * 0.08).cos() * 0.35).collect();
        let logits_ref = gemv(&w_lm, &x, vocab, n_embd);
        let mut ref_pairs: Vec<(f32, usize)> = logits_ref.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        ref_pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        ref_pairs.truncate(16);

        let l0 = gemv(&slice_rows(&w_lm, vocab, n_embd, 0), &x, vocab / 2, n_embd);
        let l1 = gemv(&slice_rows(&w_lm, vocab, n_embd, 1), &x, vocab / 2, n_embd);
        let mut top0: Vec<(f32, usize)> = l0.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        top0.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        top0.truncate(16);
        let mut top1: Vec<(f32, usize)> = l1.iter().enumerate().map(|(i, &v)| (v, vocab / 2 + i)).collect();
        top1.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        top1.truncate(16);
        let mut merged = [top0, top1].concat();
        merged.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        merged.truncate(16);

        assert_eq!(ref_pairs.len(), merged.len());
        for (a, b) in ref_pairs.iter().zip(merged.iter()) {
            assert_eq!(a.1, b.1, "LM head Top-16 token id mismatch");
            assert!((a.0 - b.0).abs() < 1e-4, "LM head Top-16 logit mismatch");
        }
    }

    #[test]
    fn ethernet_800gbe_4lane_and_8lane_scaling() {
        let t2 = Tp2Topology::p150a_dual_800g(2, 0x01);
        let t4 = Tp2Topology::p150a_dual_800g_4lane();
        let t8 = Tp2Topology::p150a_dual_800g_8lane();
        assert!((t2.link.link_bandwidth_gbs() - 100.0).abs() < 1e-6);
        assert!((t4.link.link_bandwidth_gbs() - 200.0).abs() < 1e-6);
        assert!((t8.link.link_bandwidth_gbs() - 400.0).abs() < 1e-6);
        let payload = 1024 * 1024;
        assert!(t4.link.estimate_1hop_us(payload) < t2.link.estimate_1hop_us(payload));
        assert!(t8.link.estimate_1hop_us(payload) < t4.link.estimate_1hop_us(payload));
    }

    #[test]
    fn qwen4_ep2_moe_dispatch_combine_parity() {
        let n_embd = 32usize;
        let n_ff = 64usize;
        let n_experts = 8usize;
        let topk = 2usize;
        let x: Vec<f32> = (0..n_embd).map(|i| ((i + 1) as f32 * 0.17).sin() * 0.4).collect();
        let chosen = [1usize, 6usize];
        let weights = [0.65f32, 0.35f32];
        let mut wg_all = Vec::new();
        let mut wu_all = Vec::new();
        let mut wd_all = Vec::new();
        for e in 0..n_experts {
            let off = (e + 1) as f32 * 0.03;
            wg_all.push((0..n_ff * n_embd).map(|i| ((i + 1) as f32 * 0.05 + off).sin() * 0.2).collect::<Vec<f32>>());
            wu_all.push((0..n_ff * n_embd).map(|i| ((i + 1) as f32 * 0.07 + off).cos() * 0.2).collect::<Vec<f32>>());
            wd_all.push((0..n_embd * n_ff).map(|i| ((i + 1) as f32 * 0.09 + off).sin() * 0.2).collect::<Vec<f32>>());
        }
        let run_exp = |e: usize| -> Vec<f32> {
            let g = gemv(&wg_all[e], &x, n_ff, n_embd);
            let u = gemv(&wu_all[e], &x, n_ff, n_embd);
            let act: Vec<f32> = g.iter().zip(u.iter()).map(|(&gv, &uv)| silu(gv) * uv).collect();
            gemv(&wd_all[e], &act, n_embd, n_ff)
        };

        let mut ref_out = vec![0.0f32; n_embd];
        for s in 0..topk {
            let y = run_exp(chosen[s]);
            for i in 0..n_embd {
                ref_out[i] += weights[s] * y[i];
            }
        }

        let mut rank0_out = vec![0.0f32; n_embd];
        let mut rank1_out = vec![0.0f32; n_embd];
        for s in 0..topk {
            let e = chosen[s];
            let owner = e / (n_experts / 2);
            let y = run_exp(e);
            let dst = if owner == 0 { &mut rank0_out } else { &mut rank1_out };
            for i in 0..n_embd {
                dst[i] += weights[s] * y[i];
            }
        }

        let ccl = Tp2Collectives::new(Tp2Topology::p150a_dual_800g_4lane());
        let (from_r1, from_r0) = ccl.ep2_all_to_all(&rank0_out, &rank1_out);
        let mut ep2_r0 = vec![0.0f32; n_embd];
        let mut ep2_r1 = vec![0.0f32; n_embd];
        for i in 0..n_embd {
            ep2_r0[i] = rank0_out[i] + from_r1[i];
            ep2_r1[i] = rank1_out[i] + from_r0[i];
        }
        let err0 = ref_out.iter().zip(ep2_r0.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let err1 = ref_out.iter().zip(ep2_r1.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err0 < 1e-4 && err1 < 1e-4, "EP=2 parity err0={err0} err1={err1}");
    }

    #[test]
    fn muse_dense_tp2_gated_gqa_swiglu_and_top16_parity() {
        let n_embd = 64usize;
        let n_ff = 128usize;
        let n_head = 8usize;
        let n_kv = 2usize;
        let dh = 8usize;
        let q_dim = n_head * dh;
        let kv_dim = n_kv * dh;
        let vocab = 256usize;

        let x: Vec<f32> = (0..n_embd).map(|i| ((i + 1) as f32 * 0.11).sin() * 0.5).collect();
        let wq: Vec<f32> = (0..q_dim * n_embd).map(|i| ((i + 1) as f32 * 0.04).sin() * 0.25).collect();
        let wgate: Vec<f32> = (0..q_dim * n_embd).map(|i| ((i + 1) as f32 * 0.08).cos() * 0.25).collect();
        let wk: Vec<f32> = (0..kv_dim * n_embd).map(|i| ((i + 1) as f32 * 0.12).sin() * 0.25).collect();
        let wv: Vec<f32> = (0..kv_dim * n_embd).map(|i| ((i + 1) as f32 * 0.16).cos() * 0.25).collect();
        let wo: Vec<f32> = (0..n_embd * q_dim).map(|i| ((i + 1) as f32 * 0.20).sin() * 0.25).collect();

        let run_muse_gqa = |wq_m: &[f32], wg_m: &[f32], wk_m: &[f32], wv_m: &[f32], wo_m: &[f32], nh: usize, nkv: usize| -> Vec<f32> {
            let q = gemv(wq_m, &x, nh * dh, n_embd);
            let g = gemv(wg_m, &x, nh * dh, n_embd);
            let k = gemv(wk_m, &x, nkv * dh, n_embd);
            let v = gemv(wv_m, &x, nkv * dh, n_embd);
            let groups = nh / nkv;
            let scale = 1.0 / (dh as f32).sqrt();
            let mut attn = vec![0.0f32; nh * dh];
            for h in 0..nh {
                let kh = h / groups;
                let mut dot = 0.0f32;
                for d in 0..dh {
                    dot += q[h * dh + d] * k[kh * dh + d];
                }
                let w = sigmoid(dot * scale);
                for d in 0..dh {
                    let idx = h * dh + d;
                    attn[idx] = w * v[kh * dh + d] * sigmoid(g[idx]);
                }
            }
            gemv(wo_m, &attn, n_embd, nh * dh)
        };

        let ccl = Tp2Collectives::new(Tp2Topology::p150a_dual_800g_4lane());
        let gqa_ref = run_muse_gqa(&wq, &wgate, &wk, &wv, &wo, n_head, n_kv);
        let mut gqa_r0 = run_muse_gqa(
            &slice_rows(&wq, q_dim, n_embd, 0),
            &slice_rows(&wgate, q_dim, n_embd, 0),
            &slice_rows(&wk, kv_dim, n_embd, 0),
            &slice_rows(&wv, kv_dim, n_embd, 0),
            &slice_cols(&wo, n_embd, q_dim, 0),
            n_head / 2,
            n_kv / 2,
        );
        let mut gqa_r1 = run_muse_gqa(
            &slice_rows(&wq, q_dim, n_embd, 1),
            &slice_rows(&wgate, q_dim, n_embd, 1),
            &slice_rows(&wk, kv_dim, n_embd, 1),
            &slice_rows(&wv, kv_dim, n_embd, 1),
            &slice_cols(&wo, n_embd, q_dim, 1),
            n_head / 2,
            n_kv / 2,
        );
        ccl.all_reduce_sum(&mut gqa_r0, &mut gqa_r1);
        let gqa_err = gqa_ref.iter().zip(gqa_r0.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(gqa_err < 1e-4, "Muse Gated-GQA TP=2 err={gqa_err}");

        let wg: Vec<f32> = (0..n_ff * n_embd).map(|i| ((i + 1) as f32 * 0.05).sin() * 0.25).collect();
        let wu: Vec<f32> = (0..n_ff * n_embd).map(|i| ((i + 1) as f32 * 0.09).cos() * 0.25).collect();
        let wd: Vec<f32> = (0..n_embd * n_ff).map(|i| ((i + 1) as f32 * 0.13).sin() * 0.25).collect();
        let run_ffn = |wg_m: &[f32], wu_m: &[f32], wd_m: &[f32], ff: usize| -> Vec<f32> {
            let g = gemv(wg_m, &x, ff, n_embd);
            let u = gemv(wu_m, &x, ff, n_embd);
            let act: Vec<f32> = g.iter().zip(u.iter()).map(|(&gv, &uv)| silu(gv) * uv).collect();
            gemv(wd_m, &act, n_embd, ff)
        };
        let ffn_ref = run_ffn(&wg, &wu, &wd, n_ff);
        let mut ffn_r0 = run_ffn(&slice_rows(&wg, n_ff, n_embd, 0), &slice_rows(&wu, n_ff, n_embd, 0), &slice_cols(&wd, n_embd, n_ff, 0), n_ff / 2);
        let mut ffn_r1 = run_ffn(&slice_rows(&wg, n_ff, n_embd, 1), &slice_rows(&wu, n_ff, n_embd, 1), &slice_cols(&wd, n_embd, n_ff, 1), n_ff / 2);
        ccl.all_reduce_sum(&mut ffn_r0, &mut ffn_r1);
        let ffn_err = ffn_ref.iter().zip(ffn_r0.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(ffn_err < 1e-4, "Muse Dense FFN TP=2 err={ffn_err}");

        let w_lm: Vec<f32> = (0..vocab * n_embd).map(|i| ((i + 1) as f32 * 0.07).cos() * 0.35).collect();
        let logits_ref = gemv(&w_lm, &x, vocab, n_embd);
        let mut ref_top: Vec<Tp2Top16Candidate> = logits_ref
            .iter()
            .enumerate()
            .map(|(i, &v)| Tp2Top16Candidate { logit: v, token_id: i as i32 })
            .collect();
        ref_top.sort_by(|a, b| b.logit.total_cmp(&a.logit).then_with(|| a.token_id.cmp(&b.token_id)));
        ref_top.truncate(16);

        let l0 = gemv(&slice_rows(&w_lm, vocab, n_embd, 0), &x, vocab / 2, n_embd);
        let l1 = gemv(&slice_rows(&w_lm, vocab, n_embd, 1), &x, vocab / 2, n_embd);
        let mut t0: Vec<Tp2Top16Candidate> = l0.iter().enumerate().map(|(i, &v)| Tp2Top16Candidate { logit: v, token_id: i as i32 }).collect();
        t0.sort_by(|a, b| b.logit.total_cmp(&a.logit).then_with(|| a.token_id.cmp(&b.token_id)));
        t0.truncate(16);
        let mut t1: Vec<Tp2Top16Candidate> = l1.iter().enumerate().map(|(i, &v)| Tp2Top16Candidate { logit: v, token_id: (vocab / 2 + i) as i32 }).collect();
        t1.sort_by(|a, b| b.logit.total_cmp(&a.logit).then_with(|| a.token_id.cmp(&b.token_id)));
        t1.truncate(16);
        let merged = ccl.merge_vocab_top16(&t0, &t1);
        assert_eq!(merged.len(), 16);
        for (a, b) in ref_top.iter().zip(merged.iter()) {
            assert_eq!(a.token_id, b.token_id);
            assert!((a.logit - b.logit).abs() < 1e-4);
        }
    }
}
