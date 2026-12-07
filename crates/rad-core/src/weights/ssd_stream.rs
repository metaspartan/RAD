use anyhow::{anyhow, Result};
use rad_hip::{DevBuf, HipStream};
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use crate::weights::{dev_alloc, dequant, q4_soa_row_bytes};

pub fn ssd_stream_enabled() -> bool {
    std::env::var("RAD_SSD_STREAM")
        .ok()
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("auto"))
        .unwrap_or(false)
}

pub fn ssd_cache_mb_env() -> Option<usize> {
    std::env::var("RAD_SSD_CACHE_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&mb| mb > 0)
}

pub fn detect_system_ram_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(txt) = std::fs::read_to_string("/proc/meminfo") {
            for line in txt.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    if let Some(kb_s) = rest.split_whitespace().next() {
                        if let Ok(kb) = kb_s.parse::<u64>() {
                            return kb * 1024;
                        }
                    }
                }
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = std::process::Command::new("sysctl").args(["-n", "hw.memsize"]).output() {
            if let Ok(s) = std::str::from_utf8(&out.stdout) {
                if let Ok(b) = s.trim().parse::<u64>() {
                    if b > 0 {
                        return b;
                    }
                }
            }
        }
    }
    #[cfg(target_os = "windows")]
    {
        #[repr(C)]
        struct MemStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemStatusEx) -> i32;
        }
        let mut st = MemStatusEx {
            dw_length: std::mem::size_of::<MemStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        if unsafe { GlobalMemoryStatusEx(&mut st) } != 0 && st.ull_total_phys > 0 {
            return st.ull_total_phys;
        }
    }
    32u64 * 1024 * 1024 * 1024
}

pub fn read_exact_at(file: &File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    let mut done = 0usize;
    while done < buf.len() {
        #[cfg(unix)]
        let n = {
            use std::os::unix::fs::FileExt;
            file.read_at(&mut buf[done..], offset + done as u64)?
        };
        #[cfg(windows)]
        let n = {
            use std::os::windows::fs::FileExt;
            file.seek_read(&mut buf[done..], offset + done as u64)?
        };
        if n == 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "short ssd read"));
        }
        done += n;
    }
    Ok(())
}

struct PleCacheInner {
    tick: u64,
    map: HashMap<usize, (u64, usize)>,
    slots: Vec<(usize, Vec<f32>)>,
    free: Vec<usize>,
}

pub struct SsdPleReader {
    file: File,
    table_off: u64,
    table_rows: usize,
    table_ggml_type: u32,
    row_bytes: usize,
    cache: Mutex<PleCacheInner>,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl SsdPleReader {
    pub fn open(
        path: &Path,
        table_off: u64,
        table_rows: usize,
        table_ggml_type: u32,
        row_bytes: usize,
        head_dim: usize,
    ) -> Result<Self> {
        let file = File::open(path)?;
        let cap = std::env::var("RAD_PLE_CACHE_ROWS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n >= 256)
            .unwrap_or(65536);
        let free: Vec<usize> = (0..cap).rev().collect();
        let slots = (0..cap).map(|_| (usize::MAX, vec![0.0f32; head_dim])).collect();
        Ok(Self {
            file,
            table_off,
            table_rows,
            table_ggml_type,
            row_bytes,
            cache: Mutex::new(PleCacheInner {
                tick: 0,
                map: HashMap::with_capacity(cap.min(65536)),
                slots,
                free,
            }),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        })
    }

    pub fn read_row(&self, row: usize, dst: &mut [f32], decode_fn: fn(u32, &[u8], &mut [f32])) {
        if row >= self.table_rows {
            dst.fill(0.0);
            return;
        }
        {
            let mut g = self.cache.lock().unwrap();
            if let Some(&( _, slot)) = g.map.get(&row) {
                g.tick += 1;
                let t = g.tick;
                if let Some(entry) = g.map.get_mut(&row) {
                    entry.0 = t;
                }
                dst.copy_from_slice(&g.slots[slot].1[..dst.len()]);
                self.hits.fetch_add(1, Ordering::Relaxed);
                return;
            }
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        let mut raw = vec![0u8; self.row_bytes];
        let off = self.table_off + (row as u64) * (self.row_bytes as u64);
        if read_exact_at(&self.file, off, &mut raw).is_ok() {
            decode_fn(self.table_ggml_type, &raw, dst);
        } else {
            dst.fill(0.0);
            return;
        }
        let mut g = self.cache.lock().unwrap();
        if g.map.contains_key(&row) {
            return;
        }
        let slot = if let Some(s) = g.free.pop() {
            s
        } else {
            let mut best_k = usize::MAX;
            let mut best_t = u64::MAX;
            let mut best_s = 0usize;
            for (&k, &(t, s)) in g.map.iter() {
                if t < best_t {
                    best_t = t;
                    best_k = k;
                    best_s = s;
                }
            }
            if best_k != usize::MAX {
                g.map.remove(&best_k);
            }
            best_s
        };
        g.tick += 1;
        let t = g.tick;
        g.slots[slot].0 = row;
        g.slots[slot].1[..dst.len()].copy_from_slice(dst);
        g.map.insert(row, (t, slot));
    }

    pub fn stats(&self) -> (u64, u64) {
        (self.hits.load(Ordering::Relaxed), self.misses.load(Ordering::Relaxed))
    }
}

#[derive(Clone)]
pub struct SsdTensorDesc {
    pub path: PathBuf,
    pub file: Arc<File>,
    pub offset: u64,
    pub ggml_type: u32,
    pub exp_src_bytes: usize,
    pub n_out: usize,
    pub n_in: usize,
}

struct MoeCacheState {
    tick: u64,
    n_slots: usize,
    map: HashMap<(usize, usize), (u64, usize)>,
    slot_owner: Vec<Option<(usize, usize)>>,
    slot_tick: Vec<u64>,
    free: Vec<usize>,
}

struct MoeRamCache {
    max_entries: usize,
    tick: u64,
    map: HashMap<(usize, usize), (u64, Arc<Vec<u8>>)>,
}

pub struct SsdMoePool {
    pub pool_gate: DevBuf,
    pub pool_up: DevBuf,
    pub pool_down: DevBuf,
    pub n_slots: usize,
    pub exp_q4_gu_bytes: usize,
    pub exp_q4_dn_bytes: usize,
    pub n_ff_exp: usize,
    pub n_embd: usize,
    state: Mutex<MoeCacheState>,
    ram: Mutex<MoeRamCache>,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl SsdMoePool {
    pub fn new(n_ff_exp: usize, n_embd: usize, budget_bytes: usize) -> Result<Arc<Self>> {
        let nblk_in = n_embd / 32;
        let nblk_ff = n_ff_exp / 32;
        let exp_q4_gu_bytes = n_ff_exp * q4_soa_row_bytes(nblk_in);
        let exp_q4_dn_bytes = n_embd * q4_soa_row_bytes(nblk_ff);
        let slot_bytes = exp_q4_gu_bytes * 2 + exp_q4_dn_bytes;
        let max_slots = (budget_bytes / slot_bytes.max(1)).clamp(32, 16384);
        let ram_budget = std::env::var("RAD_SSD_RAM_CACHE_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|mb| mb << 20)
            .unwrap_or_else(|| ((detect_system_ram_bytes() as usize * 38) / 100).min(14usize << 30));
        let ram_max = ram_budget / slot_bytes.max(1);
        let pool_gate = dev_alloc(max_slots * exp_q4_gu_bytes)?;
        let pool_up = dev_alloc(max_slots * exp_q4_gu_bytes)?;
        let pool_down = dev_alloc(max_slots * exp_q4_dn_bytes)?;
        eprintln!(
            "rad: SSD MoE expert LRU cache initialized ({} VRAM slots [{:.1} MB] + {} RAM slots [{:.1} MB], {:.2} MB/expert)",
            max_slots,
            (max_slots * slot_bytes) as f64 / (1024.0 * 1024.0),
            ram_max,
            (ram_max * slot_bytes) as f64 / (1024.0 * 1024.0),
            slot_bytes as f64 / (1024.0 * 1024.0),
        );
        let free: Vec<usize> = (0..max_slots).rev().collect();
        Ok(Arc::new(Self {
            pool_gate,
            pool_up,
            pool_down,
            n_slots: max_slots,
            exp_q4_gu_bytes,
            exp_q4_dn_bytes,
            n_ff_exp,
            n_embd,
            state: Mutex::new(MoeCacheState {
                tick: 0,
                n_slots: max_slots,
                map: HashMap::with_capacity(max_slots),
                slot_owner: vec![None; max_slots],
                slot_tick: vec![0u64; max_slots],
                free,
            }),
            ram: Mutex::new(MoeRamCache {
                max_entries: ram_max,
                tick: 0,
                map: HashMap::with_capacity(ram_max.min(8192)),
            }),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }))
    }

    pub fn stats(&self) -> (u64, u64) {
        (self.hits.load(Ordering::Relaxed), self.misses.load(Ordering::Relaxed))
    }

    pub fn ensure_batch(
        &self,
        stream: HipStream,
        layer_idx: usize,
        gate_desc: &SsdTensorDesc,
        up_desc: &SsdTensorDesc,
        down_desc: &SsdTensorDesc,
        exp_ids: &[i32],
        out_slots: &mut [i32],
    ) -> Result<()> {
        let mut unique: Vec<usize> = Vec::with_capacity(exp_ids.len());
        for &eid in exp_ids {
            let e = eid.max(0) as usize;
            if !unique.contains(&e) {
                unique.push(e);
            }
        }
        if unique.len() > self.n_slots {
            anyhow::bail!(
                "SSD MoE cache too small ({} slots) for {} unique active experts; increase --ssd-cache-mb",
                self.n_slots,
                unique.len()
            );
        }
        let mut resolved: HashMap<usize, usize> = HashMap::with_capacity(unique.len());
        let mut misses: Vec<(usize, usize)> = Vec::new();
        {
            let mut st = self.state.lock().unwrap();
            st.tick += 1;
            let now = st.tick;
            let mut pinned_slots: Vec<bool> = vec![false; st.n_slots];
            let mut to_alloc: Vec<usize> = Vec::new();
            for &e in &unique {
                if let Some(entry) = st.map.get_mut(&(layer_idx, e)) {
                    entry.0 = now;
                    let slot = entry.1;
                    st.slot_tick[slot] = now;
                    pinned_slots[slot] = true;
                    resolved.insert(e, slot);
                    self.hits.fetch_add(1, Ordering::Relaxed);
                } else {
                    to_alloc.push(e);
                    self.misses.fetch_add(1, Ordering::Relaxed);
                }
            }
            for e in to_alloc {
                let slot = if let Some(s) = st.free.pop() {
                    s
                } else {
                    let mut vic_slot = usize::MAX;
                    let mut vic_tick = u64::MAX;
                    for s in 0..st.n_slots {
                        if !pinned_slots[s] && st.slot_tick[s] < vic_tick {
                            vic_tick = st.slot_tick[s];
                            vic_slot = s;
                        }
                    }
                    if vic_slot == usize::MAX {
                        anyhow::bail!("no evictable SSD MoE cache slot");
                    }
                    if let Some(old_key) = st.slot_owner[vic_slot].take() {
                        st.map.remove(&old_key);
                    }
                    vic_slot
                };
                pinned_slots[slot] = true;
                st.slot_owner[slot] = Some((layer_idx, e));
                st.slot_tick[slot] = now;
                st.map.insert((layer_idx, e), (now, slot));
                resolved.insert(e, slot);
                misses.push((e, slot));
            }
        }
        if !misses.is_empty() {
            let n_miss = misses.len();
            let gu_b = self.exp_q4_gu_bytes;
            let dn_b = self.exp_q4_dn_bytes;
            let slot_b = gu_b * 2 + dn_b;
            let n_ff = self.n_ff_exp;
            let n_embd = self.n_embd;
            let mut packed: Vec<Option<Arc<Vec<u8>>>> = vec![None; n_miss];
            let mut disk_misses: Vec<(usize, usize)> = Vec::new();
            {
                let mut rc = self.ram.lock().unwrap();
                if rc.max_entries > 0 {
                    rc.tick += 1;
                    let t = rc.tick;
                    for (mi, &(e, _)) in misses.iter().enumerate() {
                        if let Some(ent) = rc.map.get_mut(&(layer_idx, e)) {
                            ent.0 = t;
                            packed[mi] = Some(Arc::clone(&ent.1));
                        } else {
                            disk_misses.push((mi, e));
                        }
                    }
                } else {
                    for (mi, &(e, _)) in misses.iter().enumerate() {
                        disk_misses.push((mi, e));
                    }
                }
            }
            if !disk_misses.is_empty() {
                let mut loaded: Vec<(usize, usize, Vec<u8>)> = disk_misses
                    .iter()
                    .map(|&(mi, e)| (mi, e, vec![0u8; slot_b]))
                    .collect();
                let err_slot: Mutex<Option<anyhow::Error>> = Mutex::new(None);
                std::thread::scope(|sc| {
                    for &mut (_, e, ref mut dst) in &mut loaded {
                        let err_ref = &err_slot;
                        sc.spawn(move || {
                            let res = (|| -> Result<()> {
                                let mut raw_g = vec![0u8; gate_desc.exp_src_bytes];
                                read_exact_at(&gate_desc.file, gate_desc.offset + (e as u64) * (gate_desc.exp_src_bytes as u64), &mut raw_g)?;
                                let qg = dequant::convert_gguf_to_q4_soa(gate_desc.ggml_type, &raw_g, n_ff, n_embd);
                                dst[..gu_b].copy_from_slice(&qg);

                                let mut raw_u = vec![0u8; up_desc.exp_src_bytes];
                                read_exact_at(&up_desc.file, up_desc.offset + (e as u64) * (up_desc.exp_src_bytes as u64), &mut raw_u)?;
                                let qu = dequant::convert_gguf_to_q4_soa(up_desc.ggml_type, &raw_u, n_ff, n_embd);
                                dst[gu_b..gu_b * 2].copy_from_slice(&qu);

                                let mut raw_d = vec![0u8; down_desc.exp_src_bytes];
                                read_exact_at(&down_desc.file, down_desc.offset + (e as u64) * (down_desc.exp_src_bytes as u64), &mut raw_d)?;
                                let qd = dequant::convert_gguf_to_q4_soa(down_desc.ggml_type, &raw_d, n_embd, n_ff);
                                dst[gu_b * 2..].copy_from_slice(&qd);
                                Ok(())
                            })();
                            if let Err(err) = res {
                                let mut g = err_ref.lock().unwrap();
                                if g.is_none() {
                                    *g = Some(err);
                                }
                            }
                        });
                    }
                });
                if let Some(err) = err_slot.into_inner().unwrap() {
                    return Err(err);
                }
                let mut rc = self.ram.lock().unwrap();
                for (mi, e, buf) in loaded {
                    let arc = Arc::new(buf);
                    if rc.max_entries > 0 {
                        rc.tick += 1;
                        let t = rc.tick;
                        if rc.map.len() >= rc.max_entries && !rc.map.contains_key(&(layer_idx, e)) {
                            if let Some((&ev_k, _)) = rc.map.iter().min_by_key(|(_, (tk, _))| *tk) {
                                rc.map.remove(&ev_k);
                            }
                        }
                        rc.map.insert((layer_idx, e), (t, Arc::clone(&arc)));
                    }
                    packed[mi] = Some(arc);
                }
            }
            for (mi, &(_, slot)) in misses.iter().enumerate() {
                let buf = packed[mi].as_ref().unwrap();
                unsafe {
                    let dst_g = (self.pool_gate.ptr as *mut u8).add(slot * gu_b);
                    let dst_u = (self.pool_up.ptr as *mut u8).add(slot * gu_b);
                    let dst_d = (self.pool_down.ptr as *mut u8).add(slot * dn_b);
                    let rc1 = rad_hip::hipMemcpyAsync(dst_g as *mut core::ffi::c_void, buf.as_ptr() as *const core::ffi::c_void, gu_b, rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, stream);
                    let rc2 = rad_hip::hipMemcpyAsync(dst_u as *mut core::ffi::c_void, buf[gu_b..].as_ptr() as *const core::ffi::c_void, gu_b, rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, stream);
                    let rc3 = rad_hip::hipMemcpyAsync(dst_d as *mut core::ffi::c_void, buf[gu_b * 2..].as_ptr() as *const core::ffi::c_void, dn_b, rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, stream);
                    if rc1 != rad_hip::HIP_SUCCESS || rc2 != rad_hip::HIP_SUCCESS || rc3 != rad_hip::HIP_SUCCESS {
                        anyhow::bail!("SSD MoE H2D upload failed rc={rc1}/{rc2}/{rc3}");
                    }
                }
            }
            unsafe {
                let rc = rad_hip::hipStreamSynchronize(stream);
                if rc != rad_hip::HIP_SUCCESS {
                    anyhow::bail!("SSD MoE stream sync failed rc={rc}");
                }
            }
        }
        for (i, &eid) in exp_ids.iter().enumerate() {
            let e = eid.max(0) as usize;
            out_slots[i] = *resolved.get(&e).ok_or_else(|| anyhow!("missing resolved slot for expert {e}"))? as i32;
        }
        Ok(())
    }
}

pub struct SsdMoeLayer {
    pub layer_idx: usize,
    pub pool: Arc<SsdMoePool>,
    pub gate: SsdTensorDesc,
    pub up: SsdTensorDesc,
    pub down: SsdTensorDesc,
}

pub fn build_ssd_gguf_desc(
    g: &rad_gguf::GgufFile,
    weight_name: &str,
) -> Result<(SsdTensorDesc, usize, usize, usize)> {
    let t = g.tensors.get(weight_name).ok_or_else(|| anyhow!("missing gguf tensor {weight_name}"))?;
    let (path, offset, _size, ggml_type) = g
        .tensor_file_loc(weight_name)
        .ok_or_else(|| anyhow!("missing file location for {weight_name}"))?;
    if t.n_dims < 3 {
        anyhow::bail!("expected 3D expert tensor for {weight_name}");
    }
    let n_in = t.dims[0] as usize;
    let n_out = t.dims[1] as usize;
    let n_exp = t.dims[2] as usize;
    let (blk_e, blk_b) = rad_gguf::ggml_type_block(ggml_type);
    let exp_src_bytes = (n_in * n_out / blk_e as usize) * blk_b as usize;
    let file = Arc::new(File::open(path)?);
    Ok((
        SsdTensorDesc {
            path: path.to_path_buf(),
            file,
            offset,
            ggml_type,
            exp_src_bytes,
            n_out,
            n_in,
        },
        n_exp,
        n_out,
        n_in,
    ))
}
