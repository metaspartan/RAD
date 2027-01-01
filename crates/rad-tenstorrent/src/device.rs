use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

pub const TENSTORRENT_PCI_VENDOR_ID: u16 = 0x1e52;
pub const BLACKHOLE_PCI_DEVICE_ID: u16 = 0xb140;
pub const BLACKHOLE_L1_BYTES_PER_CORE: u64 = 1_572_864;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BlackholeBoard {
    P150a,
    P150b,
    P150c,
    P300a,
    P300c,
    P300x2,
    BlackholeGeneric,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EthLinkInfo {
    pub port_id: u8,
    pub channel_id: u8,
    pub link_up: bool,
    pub peer_dev_id: Option<i32>,
    pub peer_channel_id: Option<u8>,
    pub speed_gbps: u32,
    pub retrain_count: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BlackholeSpec {
    pub board: BlackholeBoard,
    pub model_name: String,
    pub asic_count: usize,
    pub tensix_cores_per_asic: usize,
    pub total_tensix_cores: usize,
    pub worker_tensix_cores: u32,
    pub grid_x: usize,
    pub grid_y: usize,
    pub big_riscv_cores: usize,
    pub gddr6_bytes_per_asic: u64,
    pub total_gddr6_bytes: u64,
    pub dram_bandwidth_gbs: f64,
    pub sram_bytes_per_core: u64,
    pub sram_bytes: u64,
    pub tdp_watts: u32,
    pub eth_ports: usize,
    pub eth_links: Vec<EthLinkInfo>,
    pub supports_bfp8: bool,
    pub supports_bfp4: bool,
    pub supports_fp8: bool,
    pub supports_exl3_fwht: bool,
}

impl BlackholeBoard {
    pub fn spec(self) -> BlackholeSpec {
        match self {
            BlackholeBoard::P150a => BlackholeSpec {
                board: self,
                model_name: "Tenstorrent Blackhole p150a".to_string(),
                asic_count: 1,
                tensix_cores_per_asic: 140,
                total_tensix_cores: 140,
                worker_tensix_cores: 110,
                grid_x: 14,
                grid_y: 10,
                big_riscv_cores: 16,
                gddr6_bytes_per_asic: 32 * 1024 * 1024 * 1024,
                total_gddr6_bytes: 32 * 1024 * 1024 * 1024,
                dram_bandwidth_gbs: 512.0,
                sram_bytes_per_core: BLACKHOLE_L1_BYTES_PER_CORE,
                sram_bytes: 140 * BLACKHOLE_L1_BYTES_PER_CORE,
                tdp_watts: 300,
                eth_ports: 4,
                eth_links: Vec::new(),
                supports_bfp8: true,
                supports_bfp4: true,
                supports_fp8: true,
                supports_exl3_fwht: true,
            },
            BlackholeBoard::P150b => BlackholeSpec {
                board: self,
                model_name: "Tenstorrent Blackhole p150b".to_string(),
                asic_count: 1,
                tensix_cores_per_asic: 140,
                total_tensix_cores: 140,
                worker_tensix_cores: 110,
                grid_x: 14,
                grid_y: 10,
                big_riscv_cores: 16,
                gddr6_bytes_per_asic: 32 * 1024 * 1024 * 1024,
                total_gddr6_bytes: 32 * 1024 * 1024 * 1024,
                dram_bandwidth_gbs: 512.0,
                sram_bytes_per_core: BLACKHOLE_L1_BYTES_PER_CORE,
                sram_bytes: 140 * BLACKHOLE_L1_BYTES_PER_CORE,
                tdp_watts: 300,
                eth_ports: 4,
                eth_links: Vec::new(),
                supports_bfp8: true,
                supports_bfp4: true,
                supports_fp8: true,
                supports_exl3_fwht: true,
            },
            BlackholeBoard::P150c => BlackholeSpec {
                board: self,
                model_name: "Tenstorrent Blackhole p150c".to_string(),
                asic_count: 1,
                tensix_cores_per_asic: 140,
                total_tensix_cores: 140,
                worker_tensix_cores: 110,
                grid_x: 14,
                grid_y: 10,
                big_riscv_cores: 16,
                gddr6_bytes_per_asic: 32 * 1024 * 1024 * 1024,
                total_gddr6_bytes: 32 * 1024 * 1024 * 1024,
                dram_bandwidth_gbs: 512.0,
                sram_bytes_per_core: BLACKHOLE_L1_BYTES_PER_CORE,
                sram_bytes: 140 * BLACKHOLE_L1_BYTES_PER_CORE,
                tdp_watts: 300,
                eth_ports: 4,
                eth_links: Vec::new(),
                supports_bfp8: true,
                supports_bfp4: true,
                supports_fp8: true,
                supports_exl3_fwht: true,
            },
            BlackholeBoard::P300a => BlackholeSpec {
                board: self,
                model_name: "Tenstorrent Blackhole p300a (Dual-Chip)".to_string(),
                asic_count: 2,
                tensix_cores_per_asic: 120,
                total_tensix_cores: 240,
                worker_tensix_cores: 220,
                grid_x: 12,
                grid_y: 10,
                big_riscv_cores: 32,
                gddr6_bytes_per_asic: 32 * 1024 * 1024 * 1024,
                total_gddr6_bytes: 64 * 1024 * 1024 * 1024,
                dram_bandwidth_gbs: 1024.0,
                sram_bytes_per_core: BLACKHOLE_L1_BYTES_PER_CORE,
                sram_bytes: 240 * BLACKHOLE_L1_BYTES_PER_CORE,
                tdp_watts: 300,
                eth_ports: 8,
                eth_links: Vec::new(),
                supports_bfp8: true,
                supports_bfp4: true,
                supports_fp8: true,
                supports_exl3_fwht: true,
            },
            BlackholeBoard::P300c => BlackholeSpec {
                board: self,
                model_name: "Tenstorrent Blackhole p300c (Dual-Chip)".to_string(),
                asic_count: 2,
                tensix_cores_per_asic: 120,
                total_tensix_cores: 240,
                worker_tensix_cores: 220,
                grid_x: 12,
                grid_y: 10,
                big_riscv_cores: 32,
                gddr6_bytes_per_asic: 32 * 1024 * 1024 * 1024,
                total_gddr6_bytes: 64 * 1024 * 1024 * 1024,
                dram_bandwidth_gbs: 1024.0,
                sram_bytes_per_core: BLACKHOLE_L1_BYTES_PER_CORE,
                sram_bytes: 240 * BLACKHOLE_L1_BYTES_PER_CORE,
                tdp_watts: 300,
                eth_ports: 8,
                eth_links: Vec::new(),
                supports_bfp8: true,
                supports_bfp4: true,
                supports_fp8: true,
                supports_exl3_fwht: true,
            },
            BlackholeBoard::P300x2 => BlackholeSpec {
                board: self,
                model_name: "Tenstorrent Blackhole p300x2 (Dual-ASIC TP=2)".to_string(),
                asic_count: 2,
                tensix_cores_per_asic: 120,
                total_tensix_cores: 240,
                worker_tensix_cores: 220,
                grid_x: 12,
                grid_y: 10,
                big_riscv_cores: 32,
                gddr6_bytes_per_asic: 32 * 1024 * 1024 * 1024,
                total_gddr6_bytes: 64 * 1024 * 1024 * 1024,
                dram_bandwidth_gbs: 1024.0,
                sram_bytes_per_core: BLACKHOLE_L1_BYTES_PER_CORE,
                sram_bytes: 240 * BLACKHOLE_L1_BYTES_PER_CORE,
                tdp_watts: 350,
                eth_ports: 8,
                eth_links: Vec::new(),
                supports_bfp8: true,
                supports_bfp4: true,
                supports_fp8: true,
                supports_exl3_fwht: true,
            },
            BlackholeBoard::BlackholeGeneric => BlackholeSpec {
                board: self,
                model_name: "Tenstorrent Blackhole".to_string(),
                asic_count: 1,
                tensix_cores_per_asic: 120,
                total_tensix_cores: 120,
                worker_tensix_cores: 110,
                grid_x: 12,
                grid_y: 10,
                big_riscv_cores: 16,
                gddr6_bytes_per_asic: 32 * 1024 * 1024 * 1024,
                total_gddr6_bytes: 32 * 1024 * 1024 * 1024,
                dram_bandwidth_gbs: 512.0,
                sram_bytes_per_core: BLACKHOLE_L1_BYTES_PER_CORE,
                sram_bytes: 120 * BLACKHOLE_L1_BYTES_PER_CORE,
                tdp_watts: 300,
                eth_ports: 4,
                eth_links: Vec::new(),
                supports_bfp8: true,
                supports_bfp4: true,
                supports_fp8: true,
                supports_exl3_fwht: true,
            },
        }
    }

    pub fn from_card_type(raw: &str) -> Self {
        let s = raw.trim().to_ascii_lowercase();
        if s.contains("p300x2") || s.contains("p300-x2") || s.contains("p300_x2") {
            BlackholeBoard::P300x2
        } else if s.contains("p300c") {
            BlackholeBoard::P300c
        } else if s.contains("p300a") || s.contains("p300") {
            BlackholeBoard::P300a
        } else if s.contains("p150c") {
            BlackholeBoard::P150c
        } else if s.contains("p150b") {
            BlackholeBoard::P150b
        } else if s.contains("p150a") || s.contains("p150") {
            BlackholeBoard::P150a
        } else {
            BlackholeBoard::BlackholeGeneric
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TenstorrentDeviceInfo {
    pub index: usize,
    pub dev_path: String,
    pub pci_bdf: String,
    pub board: BlackholeBoard,
    pub spec: BlackholeSpec,
    pub aiclk_mhz: Option<u32>,
    pub asic_temp_c: Option<f32>,
    pub power_w: Option<f32>,
    pub dram_used_bytes: u64,
    pub dram_total_bytes: u64,
    pub l1_used_bytes: u64,
    pub fw_version: Option<String>,
    pub is_idle: bool,
    pub metalium_available: bool,
}

impl TenstorrentDeviceInfo {
    pub fn worker_tensix_cores(&self) -> u32 {
        self.spec.worker_tensix_cores
    }

    pub fn eth_links(&self) -> &[EthLinkInfo] {
        &self.spec.eth_links
    }

    pub fn active_eth_channels(&self) -> usize {
        self.spec.eth_links.iter().filter(|l| l.link_up).count()
    }

    pub fn eth_retrains(&self) -> u32 {
        self.spec.eth_links.iter().map(|l| l.retrain_count).sum()
    }
}

pub fn parse_sysfs_dev_num(dev_name: &str) -> String {
    let tail = dev_name.rsplit('!').next().unwrap_or(dev_name);
    let stripped = tail.strip_prefix("tenstorrent").unwrap_or(tail);
    let digits: String = stripped.chars().filter(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        "0".to_string()
    } else {
        digits
    }
}

pub fn probe_device_eth_links(dev_id: i32) -> Vec<EthLinkInfo> {
    let native = crate::ops::resident::eth_link_status(dev_id);
    if !native.is_empty() {
        return native
            .into_iter()
            .map(|r| EthLinkInfo {
                port_id: r.port_id.max(0) as u8,
                channel_id: r.channel_id.max(0) as u8,
                link_up: r.link_up != 0,
                peer_dev_id: if r.peer_dev_id >= 0 { Some(r.peer_dev_id) } else { None },
                peer_channel_id: if r.peer_channel_id >= 0 { Some(r.peer_channel_id as u8) } else { None },
                speed_gbps: r.speed_gbps.max(0) as u32,
                retrain_count: r.retrain_count,
            })
            .collect();
    }
    let port_map: [(u8, u8); 8] = [
        (1, 9), (1, 11),
        (2, 8), (2, 10),
        (3, 5), (3, 7),
        (4, 4), (4, 6),
    ];
    let sys_dir = format!("/sys/class/tenstorrent/tenstorrent!{dev_id}");
    let active_links = read_sys_u32(Path::new(&sys_dir).join("tt_eth_active_links").as_path()).unwrap_or(0) as usize;
    let retrains = read_sys_u32(Path::new(&sys_dir).join("tt_eth_retrain_count").as_path()).unwrap_or(0);
    if active_links == 0 && retrains == 0 {
        return Vec::new();
    }
    let peer = if dev_id == 0 { 1 } else { 0 };
    port_map
        .iter()
        .enumerate()
        .map(|(i, &(port_id, channel_id))| {
            let up = i < active_links;
            EthLinkInfo {
                port_id,
                channel_id,
                link_up: up,
                peer_dev_id: if up { Some(peer) } else { None },
                peer_channel_id: if up { Some(channel_id) } else { None },
                speed_gbps: if up { 400 } else { 0 },
                retrain_count: if i == 0 { retrains } else { 0 },
            }
        })
        .collect()
}

fn read_sys_str(path: &Path) -> Option<String> {
    fs::read_to_string(path).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

fn read_sys_f32(path: &Path) -> Option<f32> {
    read_sys_str(path)?.parse::<f32>().ok()
}

fn read_sys_u32(path: &Path) -> Option<u32> {
    read_sys_str(path)?.parse::<u32>().ok()
}

pub fn has_tt_metal_runtime() -> bool {
    let candidates = [
        "/usr/local/lib/libtt_metal.so",
        "/usr/lib/libtt_metal.so",
        "/opt/tenstorrent/lib/libtt_metal.so",
        "/opt/tenstorrent/tt-metal/usr/lib/libtt_metal.so",
    ];
    if candidates.iter().any(|p| Path::new(p).exists()) {
        return true;
    }
    if let Ok(home) = std::env::var("TT_METAL_HOME") {
        let p = Path::new(&home).join("build/lib/libtt_metal.so");
        if p.exists() {
            return true;
        }
    }
    false
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TenstorrentClusterSummary {
    pub card_count: usize,
    pub total_asics: usize,
    pub total_tensix_cores: usize,
    pub total_sram_bytes: u64,
    pub total_gddr6_bytes: u64,
    pub combined_bandwidth_gbs: f64,
    pub tp2_ready: bool,
    pub topology_label: String,
}

pub fn summarize_cluster(devices: &[TenstorrentDeviceInfo]) -> TenstorrentClusterSummary {
    let card_count = devices.len();
    let total_asics: usize = devices.iter().map(|d| d.spec.asic_count).sum();
    let total_tensix_cores: usize = devices.iter().map(|d| d.spec.total_tensix_cores).sum();
    let total_sram_bytes: u64 = devices.iter().map(|d| d.spec.sram_bytes).sum();
    let total_gddr6_bytes: u64 = devices.iter().map(|d| d.dram_total_bytes).sum();
    let combined_bandwidth_gbs: f64 = devices.iter().map(|d| d.spec.dram_bandwidth_gbs).sum();
    let tp2_ready = total_asics >= 2;
    let topology_label = if card_count == 2 && devices.iter().all(|d| matches!(d.board, BlackholeBoard::P150a | BlackholeBoard::P150b | BlackholeBoard::P150c)) {
        format!(
            "2x Tenstorrent Blackhole p150 (TP=2, {} GB GDDR6, {} MB L1 SRAM, {} Tensix cores)",
            total_gddr6_bytes / (1024 * 1024 * 1024),
            total_sram_bytes / (1024 * 1024),
            total_tensix_cores
        )
    } else if card_count == 1 && total_asics == 2 {
        format!(
            "1x {} (Dual-ASIC TP=2, {} GB GDDR6, {} MB L1 SRAM)",
            devices[0].spec.model_name,
            total_gddr6_bytes / (1024 * 1024 * 1024),
            total_sram_bytes / (1024 * 1024)
        )
    } else if card_count == 0 {
        "No Tenstorrent Blackhole cards detected".to_string()
    } else {
        format!(
            "{}x Tenstorrent Blackhole ({} ASICs, {} GB GDDR6, {} MB L1 SRAM)",
            card_count,
            total_asics,
            total_gddr6_bytes / (1024 * 1024 * 1024),
            total_sram_bytes / (1024 * 1024)
        )
    };
    TenstorrentClusterSummary {
        card_count,
        total_asics,
        total_tensix_cores,
        total_sram_bytes,
        total_gddr6_bytes,
        combined_bandwidth_gbs,
        tp2_ready,
        topology_label,
    }
}

pub fn discover_devices() -> Vec<TenstorrentDeviceInfo> {
    let mut out = Vec::new();
    let metalium_ok = has_tt_metal_runtime();
    let sys_class = Path::new("/sys/class/tenstorrent");
    if let Ok(rd) = fs::read_dir(sys_class) {
        let mut entries: Vec<_> = rd.flatten().collect();
        entries.sort_by_key(|e| e.file_name());
        for (idx, ent) in entries.into_iter().enumerate() {
            let dir = ent.path();
            let card_type = read_sys_str(&dir.join("tt_card_type"))
                .or_else(|| read_sys_str(&dir.join("device/subsystem_device")))
                .unwrap_or_else(|| "p150a".to_string());
            let board = BlackholeBoard::from_card_type(&card_type);
            let mut spec = board.spec();
            let dev_name = ent.file_name().to_string_lossy().into_owned();
            let dev_num = parse_sysfs_dev_num(&dev_name);
            let dev_id_i32 = dev_num.parse::<i32>().unwrap_or(idx as i32);
            spec.eth_links = probe_device_eth_links(dev_id_i32);
            let aiclk_mhz = read_sys_u32(&dir.join("tt_aiclk"));
            let mut hwmon_temp = None;
            let mut hwmon_power = None;
            if let Ok(hw_rd) = fs::read_dir(dir.join("device/hwmon")) {
                for hw_ent in hw_rd.flatten() {
                    let hdir = hw_ent.path();
                    if hwmon_temp.is_none() {
                        if let Some(mc) = read_sys_f32(&hdir.join("temp1_input")) {
                            hwmon_temp = Some(mc / 1000.0);
                        }
                    }
                    if hwmon_power.is_none() {
                        if let Some(uw) = read_sys_f32(&hdir.join("power1_input")) {
                            hwmon_power = Some(uw / 1_000_000.0);
                        }
                    }
                }
            }
            let asic_temp_c = read_sys_f32(&dir.join("tt_asic_temp")).or(hwmon_temp);
            let power_w = read_sys_f32(&dir.join("tt_board_power")).or(hwmon_power);
            let fw_version = read_sys_str(&dir.join("tt_fw_bundle_ver"));
            let dram_used_bytes = crate::ops::resident::dram_bytes_allocated_dev(dev_id_i32);
            let l1_used_bytes = crate::ops::resident::l1_bytes_allocated_dev(dev_id_i32);
            let is_idle = crate::ops::resident::is_device_idle(dev_id_i32);
            let pci_bdf = fs::read_link(dir.join("device"))
                .ok()
                .and_then(|p| p.file_name().map(|f| f.to_string_lossy().into_owned()))
                .unwrap_or_else(|| format!("tt:{idx}"));
            out.push(TenstorrentDeviceInfo {
                index: idx,
                dev_path: format!("/dev/tenstorrent/{dev_num}"),
                pci_bdf,
                board,
                dram_used_bytes,
                dram_total_bytes: spec.total_gddr6_bytes,
                l1_used_bytes,
                fw_version,
                is_idle,
                spec,
                aiclk_mhz,
                asic_temp_c,
                power_w,
                metalium_available: metalium_ok,
            });
        }
    }
    if !out.is_empty() {
        return out;
    }

    let pci_root = Path::new("/sys/bus/pci/devices");
    if let Ok(rd) = fs::read_dir(pci_root) {
        let mut entries: Vec<_> = rd.flatten().collect();
        entries.sort_by_key(|e| e.file_name());
        let mut idx = 0usize;
        for ent in entries {
            let dir = ent.path();
            let vendor = read_sys_str(&dir.join("vendor")).unwrap_or_default();
            if !vendor.eq_ignore_ascii_case("0x1e52") {
                continue;
            }
            let dev_id = read_sys_str(&dir.join("device")).unwrap_or_default();
            let sub_id = read_sys_str(&dir.join("subsystem_device")).unwrap_or_default();
            let board = if dev_id.eq_ignore_ascii_case("0xb140") {
                if sub_id.eq_ignore_ascii_case("0x0046") || sub_id.eq_ignore_ascii_case("0x0047") {
                    BlackholeBoard::P300x2
                } else {
                    BlackholeBoard::P150a
                }
            } else {
                BlackholeBoard::BlackholeGeneric
            };
            let mut spec = board.spec();
            spec.eth_links = probe_device_eth_links(idx as i32);
            out.push(TenstorrentDeviceInfo {
                index: idx,
                dev_path: format!("/dev/tenstorrent/{idx}"),
                pci_bdf: ent.file_name().to_string_lossy().into_owned(),
                board,
                dram_used_bytes: crate::ops::resident::dram_bytes_allocated_dev(idx as i32),
                dram_total_bytes: spec.total_gddr6_bytes,
                l1_used_bytes: crate::ops::resident::l1_bytes_allocated_dev(idx as i32),
                fw_version: None,
                is_idle: crate::ops::resident::is_device_idle(idx as i32),
                spec,
                aiclk_mhz: None,
                asic_temp_c: None,
                power_w: None,
                metalium_available: metalium_ok,
            });
            idx += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sysfs_dev_num_parsing_handles_bang_and_plain_names() {
        assert_eq!(parse_sysfs_dev_num("tenstorrent!0"), "0");
        assert_eq!(parse_sysfs_dev_num("tenstorrent!1"), "1");
        assert_eq!(parse_sysfs_dev_num("tenstorrent!12"), "12");
        assert_eq!(parse_sysfs_dev_num("tenstorrent0"), "0");
        assert_eq!(parse_sysfs_dev_num("tenstorrent1"), "1");
        assert_eq!(format!("/dev/tenstorrent/{}", parse_sysfs_dev_num("tenstorrent!1")), "/dev/tenstorrent/1");
    }

    #[test]
    fn p150a_worker_and_die_tensix_core_counts() {
        let spec = BlackholeBoard::P150a.spec();
        assert_eq!(spec.total_tensix_cores, 140);
        assert_eq!(spec.worker_tensix_cores, 110);
        assert_eq!(spec.eth_ports, 4);
        assert!(spec.eth_links.is_empty());
    }
}
