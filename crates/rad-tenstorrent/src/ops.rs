use crate::device::{BlackholeBoard, BlackholeSpec};
use crate::dstreamer_sram::CircularTapRing;
use crate::tile::{
    bf16_to_f32, decode_bfp4_tiles, decode_bfp8_tiles, encode_bfp4_tiles, encode_bfp8_tiles,
    f16_to_f32, f32_to_bf16, f32_to_f16, fwht_pow2_inplace,
};
#[cfg(unix)]
use std::sync::OnceLock;

pub const TQ3_CENTROIDS: [f32; 8] = [
    -2.15194, -1.34391, -0.75601, -0.24509, 0.24509, 0.75601, 1.34391, 2.15194,
];

pub const TQ4_CENTROIDS: [f32; 16] = [
    -2.73259, -2.06902, -1.61805, -1.25615, -0.94234, -0.65676, -0.38805, -0.12840, 0.12840,
    0.38805, 0.65676, 0.94234, 1.25615, 1.61805, 2.06902, 2.73259,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeWeightFormat {
    Q4_0 = 0,
    Bfp4 = 1,
    JangHt = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum L1WeightFormat {
    Bfp8 = 0,
    Bfp4 = 1,
    Q4_0 = 2,
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

#[inline]
fn tq_sign(d: usize, seed: u32) -> f32 {
    let mut h = (d as u32).wrapping_mul(0x9E37_79B1) ^ seed;
    h ^= h >> 16;
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    if (h & 1) != 0 {
        1.0
    } else {
        -1.0
    }
}

fn q4_0_dot_row(w_row: &[u8], x: &[f32]) -> f32 {
    let k_dim = x.len();
    let n_blk = k_dim / 32;
    let mut acc = 0.0f32;
    for b in 0..n_blk {
        let blk = &w_row[b * 18..(b + 1) * 18];
        let dh = u16::from_le_bytes([blk[0], blk[1]]);
        let d = f16_to_f32(dh);
        let qs = &blk[2..18];
        let xb = &x[b * 32..(b + 1) * 32];
        let mut bsum = 0.0f32;
        for j in 0..16 {
            let lo = (qs[j] & 0x0F) as i32 - 8;
            let hi = ((qs[j] >> 4) & 0x0F) as i32 - 8;
            bsum += (lo as f32) * xb[j] + (hi as f32) * xb[j + 16];
        }
        acc += d * bsum;
    }
    acc
}

fn janght_dot_row(w_row: &[u8], x: &[f32]) -> f32 {
    let k_dim = x.len();
    let n_blk = k_dim / 32;
    let mut acc = 0.0f32;
    let mut x_rot = [0.0f32; 32];
    for b in 0..n_blk {
        let blk = &w_row[b * 18..(b + 1) * 18];
        let dh = u16::from_le_bytes([blk[0], blk[1]]);
        let d = f16_to_f32(dh);
        let qs = &blk[2..18];
        x_rot.copy_from_slice(&x[b * 32..(b + 1) * 32]);
        fwht_pow2_inplace(&mut x_rot);
        let mut bsum = 0.0f32;
        for j in 0..16 {
            let lo = (qs[j] & 0x0F) as i32 - 8;
            let hi = ((qs[j] >> 4) & 0x0F) as i32 - 8;
            bsum += (lo as f32) * x_rot[j] + (hi as f32) * x_rot[j + 16];
        }
        acc += d * bsum;
    }
    acc
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RadTtEthLinkInfo {
    pub port_id: i32,
    pub channel_id: i32,
    pub link_up: i32,
    pub peer_dev_id: i32,
    pub peer_channel_id: i32,
    pub speed_gbps: i32,
    pub retrain_count: u32,
    pub reserved: u32,
}

#[cfg(unix)]
struct NativeTtOps {
    has_metalium: unsafe extern "C" fn() -> i32,
    device_count: unsafe extern "C" fn() -> i32,
    matmul_bfp8_dev: unsafe extern "C" fn(i32, *const f32, *const u8, *mut f32, i32, i32, i32, i32) -> i32,
    matmul_bfp4_dev: Option<unsafe extern "C" fn(i32, *const f32, *const u8, *mut f32, i32, i32, i32, i32) -> i32>,
    l1_sharded_matmul_dev: Option<unsafe extern "C" fn(i32, *const f32, *const u8, *mut f32, i32, i32, i32, i32, i32, i32) -> i32>,
    rmsnorm_rope_dev: unsafe extern "C" fn(i32, *mut f32, *const f32, *const f32, *const f32, i32, i32, i32, f32) -> i32,
    sdpa_dev: unsafe extern "C" fn(i32, *const f32, *const f32, *const f32, *mut f32, i32, i32, i32, i32) -> i32,
    exl3_dequant_dev: unsafe extern "C" fn(i32, *const u16, *const f32, *mut f32, i32) -> i32,
    allreduce_f32_dev: unsafe extern "C" fn(i32, i32, *mut f32, *mut f32, i32) -> i32,
    reduce_scatter_f32_dev: Option<unsafe extern "C" fn(i32, i32, *const f32, *const f32, *mut f32, *mut f32, i32) -> i32>,
    allgather_f32_dev: Option<unsafe extern "C" fn(i32, i32, *const f32, *const f32, *mut f32, *mut f32, i32) -> i32>,
    broadcast_f32_dev: Option<unsafe extern "C" fn(i32, i32, *const f32, *mut f32, i32) -> i32>,
    dstreamer_draft_sync_dev: Option<unsafe extern "C" fn(i32, i32, *mut f32, *mut f32, *mut i32, *mut i32, i32, i32) -> i32>,
    dstreamer_attn_f16_dev: Option<unsafe extern "C" fn(i32, *const f32, *const f32, *const f32, *const u16, *const u16, *mut f32, i32, i32, i32, i32, i32, i32, i32, i32, i32) -> i32>,
    dstreamer_attn_tq_dev: Option<unsafe extern "C" fn(i32, *const f32, *const f32, *const f32, *const u32, *const u32, *mut f32, i32, i32, i32, i32, i32, i32, i32, i32) -> i32>,
    dstreamer_gru_step_split_dev: Option<unsafe extern "C" fn(i32, *const f32, *const f32, *const f32, *const f32, *const f32, *const f32, *mut f32, i32, i32, i32) -> i32>,
    dstreamer_swiglu_dev: Option<unsafe extern "C" fn(i32, *const f32, *mut f32, i32, i32) -> i32>,
    dstreamer_shortlist_lm_head_dev: Option<unsafe extern "C" fn(i32, *const u8, *const u16, i32, *const f32, *const i32, *mut i32, *mut f32, i32, i32, i32, f32) -> i32>,
    dstreamer_eviction_score_dev: Option<unsafe extern "C" fn(i32, *const f32, *const f32, f32, *mut f32, i32) -> i32>,
    gdn_conv_silu_dev: Option<unsafe extern "C" fn(i32, *const f32, *const f32, *mut f32, *mut f32, i32, i32, i32) -> i32>,
    gdn_recur_norm_gate_dev: Option<unsafe extern "C" fn(i32, *const f32, *const f32, *const f32, *const f32, *const f32, *const f32, *const f32, *mut f32, *mut f32, i32, i32, i32, i32, f32) -> i32>,
    moe_route_topk_dev: Option<unsafe extern "C" fn(i32, *const f32, *const f32, *mut i32, *mut f32, i32, i32, i32, i32, i32, f32) -> i32>,
    moe_q4_ffn_dev: Option<unsafe extern "C" fn(i32, *const f32, *const u8, *const u8, *const u8, *const i32, *const f32, *mut f32, i32, i32, i32, i32, i32, i32) -> i32>,
    tq_pack_kv_dev: Option<unsafe extern "C" fn(i32, *const f32, *const f32, *mut u32, *mut u32, i32, i32, i32, i32) -> i32>,
    tq_unpack_kv_dev: Option<unsafe extern "C" fn(i32, *const u32, *const u32, *mut f32, *mut f32, i32, i32, i32, i32) -> i32>,
    tq_paged_attn_dev: Option<unsafe extern "C" fn(i32, *const f32, *const u32, *const u32, *const i32, *const i32, *mut f32, i32, i32, i32, i32, i32, i32, i32, i32) -> i32>,
    swa_softcap_attn_dev: Option<unsafe extern "C" fn(i32, *const f32, *const f32, *const f32, *const f32, *mut f32, i32, i32, i32, i32, i32, i32, i32, f32, i32) -> i32>,
    upload_linear_q8_0_dev: Option<unsafe extern "C" fn(i32, *const u8, i32, i32, i32) -> i64>,
    upload_linear_l1_q8_0_dev: Option<unsafe extern "C" fn(i32, *const u8, i32, i32, i32) -> i64>,
    upload_linear_f32_dev: Option<unsafe extern "C" fn(i32, *const f32, i32, i32, i32) -> i64>,
    upload_linear_l1_f32_dev: Option<unsafe extern "C" fn(i32, *const f32, i32, i32, i32) -> i64>,
    upload_linear_bf16_dev: Option<unsafe extern "C" fn(i32, *const u16, i32, i32, i32) -> i64>,
    upload_linear_l1_bf16_dev: Option<unsafe extern "C" fn(i32, *const u16, i32, i32, i32) -> i64>,
    free_weights_dev: Option<unsafe extern "C" fn(i64) -> i32>,
    matmul_resident_dev: Option<unsafe extern "C" fn(i32, *const f32, i64, *mut f32, i32, i32, i32, i32) -> i32>,
    matmul_pair_resident_dev: Option<unsafe extern "C" fn(i32, *const f32, i64, i64, *mut f32, *mut f32, i32, i32, i32, i32) -> i32>,
    dram_bytes_allocated: Option<unsafe extern "C" fn() -> u64>,
    dram_bytes_allocated_dev: Option<unsafe extern "C" fn(i32) -> u64>,
    l1_bytes_allocated: Option<unsafe extern "C" fn() -> u64>,
    l1_bytes_allocated_dev: Option<unsafe extern "C" fn(i32) -> u64>,
    eth_link_status: Option<unsafe extern "C" fn(i32, *mut RadTtEthLinkInfo, i32) -> i32>,
    mesh_init_tp2: Option<unsafe extern "C" fn(i32, i32) -> i32>,
    mesh_is_tp2_active: Option<unsafe extern "C" fn() -> i32>,
    mesh_bench_allreduce_us: Option<unsafe extern "C" fn(i32, i32, *mut f64) -> i32>,
    is_idle_dev: Option<unsafe extern "C" fn(i32) -> i32>,
    moe_begin_dev: Option<unsafe extern "C" fn(i32, i32, i32, i32, i32) -> i64>,
    moe_push_experts_q8_dev: Option<unsafe extern "C" fn(i64, i32, i32, *const u8, *const u8, *const u8) -> i32>,
    moe_finish_dev: Option<unsafe extern "C" fn(i64) -> i64>,
    free_moe_dev: Option<unsafe extern "C" fn(i64) -> i32>,
    moe_resident_dev: Option<unsafe extern "C" fn(i32, i64, *const f32, *const i32, *const f32, *mut f32, i32, i32, i32) -> i32>,
    close_all: Option<unsafe extern "C" fn() -> i32>,
}

#[cfg(unix)]
unsafe impl Send for NativeTtOps {}
#[cfg(unix)]
unsafe impl Sync for NativeTtOps {}

#[cfg(unix)]
extern "C" {
    fn dlopen(filename: *const std::ffi::c_char, flags: i32) -> *mut std::ffi::c_void;
    fn dlsym(handle: *mut std::ffi::c_void, symbol: *const std::ffi::c_char) -> *mut std::ffi::c_void;
}

#[cfg(unix)]
static NATIVE_LIB: OnceLock<Option<usize>> = OnceLock::new();

#[cfg(unix)]
pub(crate) fn open_native_tt_lib() -> Option<*mut std::ffi::c_void> {
    let addr = *NATIVE_LIB.get_or_init(|| {
        let mut candidates: Vec<String> = Vec::new();
        if let Ok(p) = std::env::var("RAD_TT_OPS_LIB") {
            if !p.trim().is_empty() {
                candidates.push(p);
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                candidates.push(dir.join("librad_tt_ops.so").to_string_lossy().into_owned());
                if let Some(root) = dir.parent().and_then(|p| p.parent()) {
                    candidates.push(root.join("kernels/tenstorrent/librad_tt_ops.so").to_string_lossy().into_owned());
                }
            }
        }
        candidates.push("kernels/tenstorrent/librad_tt_ops.so".to_string());
        candidates.push("/opt/tenstorrent/lib/librad_tt_ops.so".to_string());
        candidates.push("./librad_tt_ops.so".to_string());
        candidates.push("librad_tt_ops.so".to_string());
        for path in candidates {
            let Ok(cpath) = std::ffi::CString::new(path) else {
                continue;
            };
            let handle = unsafe { dlopen(cpath.as_ptr(), 2) };
            if !handle.is_null() {
                return Some(handle as usize);
            }
        }
        None
    });
    addr.map(|p| p as *mut std::ffi::c_void)
}

#[cfg(unix)]
static NATIVE_OPS: OnceLock<Option<NativeTtOps>> = OnceLock::new();

#[cfg(unix)]
fn load_native_ops() -> Option<&'static NativeTtOps> {
    NATIVE_OPS
        .get_or_init(|| {
            let handle = open_native_tt_lib()?;
            let sym = |name: &[u8]| -> Option<*mut std::ffi::c_void> {
                let cs = std::ffi::CStr::from_bytes_with_nul(name).ok()?;
                let ptr = unsafe { dlsym(handle, cs.as_ptr()) };
                if ptr.is_null() { None } else { Some(ptr) }
            };
            if let (Some(hm), Some(dc), Some(mm), Some(rn), Some(sd), Some(ex), Some(ar)) = (
                sym(b"rad_tt_has_metalium\0"),
                sym(b"rad_tt_device_count\0"),
                sym(b"rad_tt_matmul_bfp8_dev\0"),
                sym(b"rad_tt_rmsnorm_rope_dev\0"),
                sym(b"rad_tt_sdpa_dev\0"),
                sym(b"rad_tt_exl3_dequant_fwht16_dev\0"),
                sym(b"rad_tt_tp2_allreduce_f32_dev\0"),
            ) {
                return unsafe {
                    Some(NativeTtOps {
                        has_metalium: std::mem::transmute(hm),
                        device_count: std::mem::transmute(dc),
                        matmul_bfp8_dev: std::mem::transmute(mm),
                        matmul_bfp4_dev: sym(b"rad_tt_matmul_bfp4_dev\0").map(|p| std::mem::transmute(p)),
                        l1_sharded_matmul_dev: sym(b"rad_tt_l1_sharded_matmul_dev\0").map(|p| std::mem::transmute(p)),
                        rmsnorm_rope_dev: std::mem::transmute(rn),
                        sdpa_dev: std::mem::transmute(sd),
                        exl3_dequant_dev: std::mem::transmute(ex),
                        allreduce_f32_dev: std::mem::transmute(ar),
                        reduce_scatter_f32_dev: sym(b"rad_tt_tp2_reduce_scatter_f32_dev\0").map(|p| std::mem::transmute(p)),
                        allgather_f32_dev: sym(b"rad_tt_tp2_allgather_f32_dev\0").map(|p| std::mem::transmute(p)),
                        broadcast_f32_dev: sym(b"rad_tt_tp2_broadcast_f32_dev\0").map(|p| std::mem::transmute(p)),
                        dstreamer_draft_sync_dev: sym(b"rad_tt_tp2_dstreamer_draft_sync_dev\0").map(|p| std::mem::transmute(p)),
                        dstreamer_attn_f16_dev: sym(b"rad_tt_dstreamer_attn_f16_dev\0").map(|p| std::mem::transmute(p)),
                        dstreamer_attn_tq_dev: sym(b"rad_tt_dstreamer_attn_tq_dev\0").map(|p| std::mem::transmute(p)),
                        dstreamer_gru_step_split_dev: sym(b"rad_tt_dstreamer_gru_step_split_dev\0").map(|p| std::mem::transmute(p)),
                        dstreamer_swiglu_dev: sym(b"rad_tt_dstreamer_swiglu_dev\0").map(|p| std::mem::transmute(p)),
                        dstreamer_shortlist_lm_head_dev: sym(b"rad_tt_dstreamer_shortlist_lm_head_dev\0").map(|p| std::mem::transmute(p)),
                        dstreamer_eviction_score_dev: sym(b"rad_tt_dstreamer_eviction_score_dev\0").map(|p| std::mem::transmute(p)),
                        gdn_conv_silu_dev: sym(b"rad_tt_gdn_conv_silu_dev\0").map(|p| std::mem::transmute(p)),
                        gdn_recur_norm_gate_dev: sym(b"rad_tt_gdn_recur_norm_gate_dev\0").map(|p| std::mem::transmute(p)),
                        moe_route_topk_dev: sym(b"rad_tt_moe_route_topk_dev\0").map(|p| std::mem::transmute(p)),
                        moe_q4_ffn_dev: sym(b"rad_tt_moe_q4_ffn_dev\0").map(|p| std::mem::transmute(p)),
                        tq_pack_kv_dev: sym(b"rad_tt_tq_pack_kv_dev\0").map(|p| std::mem::transmute(p)),
                        tq_unpack_kv_dev: sym(b"rad_tt_tq_unpack_kv_dev\0").map(|p| std::mem::transmute(p)),
                        tq_paged_attn_dev: sym(b"rad_tt_tq_paged_attn_dev\0").map(|p| std::mem::transmute(p)),
                        swa_softcap_attn_dev: sym(b"rad_tt_swa_softcap_attn_dev\0").map(|p| std::mem::transmute(p)),
                        upload_linear_q8_0_dev: sym(b"rad_tt_upload_linear_q8_0_dev\0").map(|p| std::mem::transmute(p)),
                        upload_linear_l1_q8_0_dev: sym(b"rad_tt_upload_linear_l1_q8_0_dev\0").map(|p| std::mem::transmute(p)),
                        upload_linear_f32_dev: sym(b"rad_tt_upload_linear_f32_dev\0").map(|p| std::mem::transmute(p)),
                        upload_linear_l1_f32_dev: sym(b"rad_tt_upload_linear_l1_f32_dev\0").map(|p| std::mem::transmute(p)),
                        upload_linear_bf16_dev: sym(b"rad_tt_upload_linear_bf16_dev\0").map(|p| std::mem::transmute(p)),
                        upload_linear_l1_bf16_dev: sym(b"rad_tt_upload_linear_l1_bf16_dev\0").map(|p| std::mem::transmute(p)),
                        free_weights_dev: sym(b"rad_tt_free_weights_dev\0").map(|p| std::mem::transmute(p)),
                        matmul_resident_dev: sym(b"rad_tt_matmul_resident_dev\0").map(|p| std::mem::transmute(p)),
                        matmul_pair_resident_dev: sym(b"rad_tt_matmul_pair_resident_dev\0").map(|p| std::mem::transmute(p)),
                        dram_bytes_allocated: sym(b"rad_tt_dram_bytes_allocated\0").map(|p| std::mem::transmute(p)),
                        dram_bytes_allocated_dev: sym(b"rad_tt_dram_bytes_allocated_dev\0").map(|p| std::mem::transmute(p)),
                        l1_bytes_allocated: sym(b"rad_tt_l1_bytes_allocated\0").map(|p| std::mem::transmute(p)),
                        l1_bytes_allocated_dev: sym(b"rad_tt_l1_bytes_allocated_dev\0").map(|p| std::mem::transmute(p)),
                        eth_link_status: sym(b"rad_tt_eth_link_status\0").map(|p| std::mem::transmute(p)),
                        mesh_init_tp2: sym(b"rad_tt_mesh_init_tp2\0").map(|p| std::mem::transmute(p)),
                        mesh_is_tp2_active: sym(b"rad_tt_mesh_is_tp2_active\0").map(|p| std::mem::transmute(p)),
                        mesh_bench_allreduce_us: sym(b"rad_tt_mesh_bench_allreduce_us\0").map(|p| std::mem::transmute(p)),
                        is_idle_dev: sym(b"rad_tt_is_idle\0").map(|p| std::mem::transmute(p)),
                        moe_begin_dev: sym(b"rad_tt_moe_begin_dev\0").map(|p| std::mem::transmute(p)),
                        moe_push_experts_q8_dev: sym(b"rad_tt_moe_push_experts_q8_dev\0").map(|p| std::mem::transmute(p)),
                        moe_finish_dev: sym(b"rad_tt_moe_finish_dev\0").map(|p| std::mem::transmute(p)),
                        free_moe_dev: sym(b"rad_tt_free_moe_dev\0").map(|p| std::mem::transmute(p)),
                        moe_resident_dev: sym(b"rad_tt_moe_resident_dev\0").map(|p| std::mem::transmute(p)),
                        close_all: sym(b"rad_tt_close_all\0").map(|p| std::mem::transmute(p)),
                    })
                };
            }
            None
        })
        .as_ref()
}

pub mod resident {
    use super::RadTtEthLinkInfo;
    #[cfg(unix)]
    use super::load_native_ops;
    #[cfg(unix)]
    use std::sync::OnceLock;

    pub fn is_tt_backend_requested() -> bool {
        let mut any_set = false;
        for k in ["RAD_BACKEND", "RAD_DEVICE"] {
            if let Ok(v) = std::env::var(k) {
                let s = v.trim().to_ascii_lowercase();
                if s.is_empty() {
                    continue;
                }
                any_set = true;
                if s == "tt"
                    || s == "tenstorrent"
                    || s == "blackhole"
                    || s == "p150a"
                    || s == "p150b"
                    || s == "p150c"
                    || s == "p300x2"
                {
                    return true;
                }
            }
        }
        #[cfg(target_os = "linux")]
        if !any_set && std::path::Path::new("/dev/tenstorrent/0").exists() {
            return true;
        }
        let _ = any_set;
        false
    }

    pub fn tt_resident_active() -> bool {
        if !is_tt_backend_requested() {
            return false;
        }
        #[cfg(unix)]
        {
            static ACTIVE: OnceLock<bool> = OnceLock::new();
            *ACTIVE.get_or_init(|| {
                if let Some(ops) = load_native_ops() {
                    let ok = unsafe {
                        (ops.has_metalium)() != 0
                            && (ops.device_count)() > 0
                            && ops.upload_linear_q8_0_dev.is_some()
                            && ops.matmul_resident_dev.is_some()
                    };
                    if ok {
                        eprintln!("rad-tt: Blackhole TT-Metalium resident GDDR6 execution ACTIVE");
                    }
                    return ok;
                }
                false
            })
        }
        #[cfg(not(unix))]
        {
            false
        }
    }

    pub fn upload_linear_q8_0_on(dev_id: i32, q8: &[u8], n_out: usize, n_in: usize, is_bfp4: bool) -> Option<i64> {
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.upload_linear_q8_0_dev {
                let h = unsafe { f(dev_id, q8.as_ptr(), n_out as i32, n_in as i32, if is_bfp4 { 1 } else { 0 }) };
                if h > 0 {
                    return Some(h);
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = (dev_id, q8, n_out, n_in, is_bfp4);
        }
        None
    }

    pub fn upload_linear_q8_0(q8: &[u8], n_out: usize, n_in: usize, is_bfp4: bool) -> Option<i64> {
        upload_linear_q8_0_on(0, q8, n_out, n_in, is_bfp4)
    }

    pub fn upload_linear_f32_on(dev_id: i32, f32_rows: &[f32], n_out: usize, n_in: usize, is_bfp4: bool) -> Option<i64> {
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.upload_linear_f32_dev {
                let h = unsafe { f(dev_id, f32_rows.as_ptr(), n_out as i32, n_in as i32, if is_bfp4 { 1 } else { 0 }) };
                if h > 0 {
                    return Some(h);
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = (dev_id, f32_rows, n_out, n_in, is_bfp4);
        }
        None
    }

    pub fn upload_linear_f32(f32_rows: &[f32], n_out: usize, n_in: usize, is_bfp4: bool) -> Option<i64> {
        upload_linear_f32_on(0, f32_rows, n_out, n_in, is_bfp4)
    }

    pub fn upload_linear_bf16_on(dev_id: i32, bf16_rows: &[u16], n_out: usize, n_in: usize, is_bfp4: bool) -> Option<i64> {
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.upload_linear_bf16_dev {
                let h = unsafe { f(dev_id, bf16_rows.as_ptr(), n_out as i32, n_in as i32, if is_bfp4 { 1 } else { 0 }) };
                if h > 0 {
                    return Some(h);
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = (dev_id, bf16_rows, n_out, n_in, is_bfp4);
        }
        None
    }

    pub fn upload_linear_bf16(bf16_rows: &[u16], n_out: usize, n_in: usize, is_bfp4: bool) -> Option<i64> {
        upload_linear_bf16_on(0, bf16_rows, n_out, n_in, is_bfp4)
    }

    pub fn free_linear(handle: i64) {
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.free_weights_dev {
                unsafe {
                    f(handle);
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = handle;
        }
    }

    pub fn matmul_resident_on(
        dev_id: i32,
        x_f32: *const f32,
        handle: i64,
        y_f32: *mut f32,
        batch: usize,
        n_in: usize,
        n_out: usize,
    ) -> bool {
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.matmul_resident_dev {
                let rc = unsafe { f(dev_id, x_f32, handle, y_f32, batch as i32, n_in as i32, n_out as i32, 0) };
                return rc == 0;
            }
        }
        #[cfg(not(unix))]
        {
            let _ = (dev_id, x_f32, handle, y_f32, batch, n_in, n_out);
        }
        false
    }

    pub fn matmul_resident(
        x_f32: *const f32,
        handle: i64,
        y_f32: *mut f32,
        batch: usize,
        n_in: usize,
        n_out: usize,
    ) -> bool {
        matmul_resident_on(0, x_f32, handle, y_f32, batch, n_in, n_out)
    }

    pub fn moe_begin_on(dev_id: i32, n_exp: usize, n_ff: usize, n_embd: usize, is_bfp4: bool) -> Option<i64> {
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.moe_begin_dev {
                let h = unsafe { f(dev_id, n_exp as i32, n_ff as i32, n_embd as i32, if is_bfp4 { 1 } else { 0 }) };
                if h > 0 {
                    return Some(h);
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = (dev_id, n_exp, n_ff, n_embd, is_bfp4);
        }
        None
    }

    pub fn moe_begin(n_exp: usize, n_ff: usize, n_embd: usize, is_bfp4: bool) -> Option<i64> {
        moe_begin_on(0, n_exp, n_ff, n_embd, is_bfp4)
    }

    pub fn moe_push_experts_q8(
        builder: i64,
        exp_start: usize,
        exp_count: usize,
        gate_q8: &[u8],
        up_q8: &[u8],
        down_q8: &[u8],
    ) -> bool {
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.moe_push_experts_q8_dev {
                let rc = unsafe {
                    f(
                        builder,
                        exp_start as i32,
                        exp_count as i32,
                        gate_q8.as_ptr(),
                        up_q8.as_ptr(),
                        down_q8.as_ptr(),
                    )
                };
                return rc == 0;
            }
        }
        #[cfg(not(unix))]
        {
            let _ = (builder, exp_start, exp_count, gate_q8, up_q8, down_q8);
        }
        false
    }

    pub fn moe_finish(builder: i64) -> Option<i64> {
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.moe_finish_dev {
                let h = unsafe { f(builder) };
                if h > 0 {
                    return Some(h);
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = builder;
        }
        None
    }

    pub fn free_moe(handle: i64) {
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.free_moe_dev {
                unsafe {
                    f(handle);
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = handle;
        }
    }

    pub fn moe_resident_on(
        dev_id: i32,
        handle: i64,
        x_f32: *const f32,
        itop: *const i32,
        wtop: *const f32,
        out_f32: *mut f32,
        batch: usize,
        topk: usize,
        act_kind: i32,
    ) -> bool {
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.moe_resident_dev {
                let rc = unsafe {
                    f(dev_id, handle, x_f32, itop, wtop, out_f32, batch as i32, topk as i32, act_kind)
                };
                return rc == 0;
            }
        }
        #[cfg(not(unix))]
        {
            let _ = (dev_id, handle, x_f32, itop, wtop, out_f32, batch, topk, act_kind);
        }
        false
    }

    pub fn moe_resident(
        handle: i64,
        x_f32: *const f32,
        itop: *const i32,
        wtop: *const f32,
        out_f32: *mut f32,
        batch: usize,
        topk: usize,
        act_kind: i32,
    ) -> bool {
        moe_resident_on(0, handle, x_f32, itop, wtop, out_f32, batch, topk, act_kind)
    }

    pub fn dram_bytes_allocated_dev(dev_id: i32) -> u64 {
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.dram_bytes_allocated_dev {
                return unsafe { f(dev_id) };
            }
            if dev_id == 0 {
                if let Some(f) = ops.dram_bytes_allocated {
                    return unsafe { f() };
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = dev_id;
        }
        0
    }

    pub fn dram_bytes_allocated() -> u64 {
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.dram_bytes_allocated {
                return unsafe { f() };
            }
        }
        0
    }

    pub fn l1_bytes_allocated_dev(dev_id: i32) -> u64 {
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.l1_bytes_allocated_dev {
                return unsafe { f(dev_id) };
            }
            if dev_id == 0 {
                if let Some(f) = ops.l1_bytes_allocated {
                    return unsafe { f() };
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = dev_id;
        }
        0
    }

    pub fn l1_bytes_allocated() -> u64 {
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.l1_bytes_allocated {
                return unsafe { f() };
            }
        }
        0
    }

    pub fn eth_link_status(dev_id: i32) -> Vec<RadTtEthLinkInfo> {
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.eth_link_status {
                let mut buf = [RadTtEthLinkInfo::default(); 8];
                let n = unsafe { f(dev_id, buf.as_mut_ptr(), buf.len() as i32) };
                if n > 0 {
                    return buf[..(n as usize).min(buf.len())].to_vec();
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = dev_id;
        }
        Vec::new()
    }

    pub fn mesh_init_tp2(dev0: i32, dev1: i32) -> bool {
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.mesh_init_tp2 {
                return unsafe { f(dev0, dev1) == 0 };
            }
        }
        #[cfg(not(unix))]
        {
            let _ = (dev0, dev1);
        }
        false
    }

    pub fn mesh_is_tp2_active() -> bool {
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.mesh_is_tp2_active {
                return unsafe { f() != 0 };
            }
        }
        false
    }

    pub fn mesh_bench_allreduce_us(n_elems: usize, iters: usize) -> Option<f64> {
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.mesh_bench_allreduce_us {
                let mut us = 0.0f64;
                let rc = unsafe { f(n_elems as i32, iters as i32, &mut us) };
                if rc == 0 {
                    return Some(us);
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = (n_elems, iters);
        }
        None
    }

    pub fn is_device_idle(dev_id: i32) -> bool {
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.is_idle_dev {
                return unsafe { f(dev_id) != 0 };
            }
        }
        #[cfg(not(unix))]
        {
            let _ = dev_id;
        }
        false
    }

    static L1_SRAM_MODE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    pub fn set_l1_sram_mode(enabled: bool) {
        L1_SRAM_MODE.store(enabled, std::sync::atomic::Ordering::SeqCst);
    }

    pub fn is_l1_sram_mode() -> bool {
        L1_SRAM_MODE.load(std::sync::atomic::Ordering::SeqCst)
    }

    thread_local! {
        static SUPPRESS_LEGACY_UPLOAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    pub fn set_tt_suppress_legacy_upload(enabled: bool) {
        SUPPRESS_LEGACY_UPLOAD.with(|c| c.set(enabled));
    }

    pub fn tt_suppress_legacy_upload() -> bool {
        SUPPRESS_LEGACY_UPLOAD.with(|c| c.get())
    }

    pub fn upload_linear_l1_q8_0_on(dev_id: i32, q8_rows: &[u8], n_out: usize, n_in: usize, is_bfp4: bool) -> Option<i64> {
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.upload_linear_l1_q8_0_dev {
                let h = unsafe { f(dev_id, q8_rows.as_ptr(), n_out as i32, n_in as i32, if is_bfp4 { 1 } else { 0 }) };
                if h > 0 {
                    return Some(h);
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = (dev_id, q8_rows, n_out, n_in, is_bfp4);
        }
        None
    }

    pub fn upload_linear_l1_q8_0(q8_rows: &[u8], n_out: usize, n_in: usize, is_bfp4: bool) -> Option<i64> {
        upload_linear_l1_q8_0_on(0, q8_rows, n_out, n_in, is_bfp4)
    }

    pub fn upload_linear_l1_f32_on(dev_id: i32, f32_rows: &[f32], n_out: usize, n_in: usize, is_bfp4: bool) -> Option<i64> {
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.upload_linear_l1_f32_dev {
                let h = unsafe { f(dev_id, f32_rows.as_ptr(), n_out as i32, n_in as i32, if is_bfp4 { 1 } else { 0 }) };
                if h > 0 {
                    return Some(h);
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = (dev_id, f32_rows, n_out, n_in, is_bfp4);
        }
        None
    }

    pub fn upload_linear_l1_f32(f32_rows: &[f32], n_out: usize, n_in: usize, is_bfp4: bool) -> Option<i64> {
        upload_linear_l1_f32_on(0, f32_rows, n_out, n_in, is_bfp4)
    }

    pub fn upload_linear_l1_bf16_on(dev_id: i32, bf16_rows: &[u16], n_out: usize, n_in: usize, is_bfp4: bool) -> Option<i64> {
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.upload_linear_l1_bf16_dev {
                let h = unsafe { f(dev_id, bf16_rows.as_ptr(), n_out as i32, n_in as i32, if is_bfp4 { 1 } else { 0 }) };
                if h > 0 {
                    return Some(h);
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = (dev_id, bf16_rows, n_out, n_in, is_bfp4);
        }
        None
    }

    pub fn upload_linear_l1_bf16(bf16_rows: &[u16], n_out: usize, n_in: usize, is_bfp4: bool) -> Option<i64> {
        upload_linear_l1_bf16_on(0, bf16_rows, n_out, n_in, is_bfp4)
    }

    pub fn matmul_pair_resident_on(
        dev_id: i32,
        x_f32: *const f32,
        h0: i64,
        h1: i64,
        y0_f32: *mut f32,
        y1_f32: *mut f32,
        batch: usize,
        n_in: usize,
        n0_out: usize,
        n1_out: usize,
    ) -> bool {
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.matmul_pair_resident_dev {
                let rc = unsafe {
                    f(dev_id, x_f32, h0, h1, y0_f32, y1_f32, batch as i32, n_in as i32, n0_out as i32, n1_out as i32)
                };
                return rc == 0;
            }
        }
        #[cfg(not(unix))]
        {
            let _ = (dev_id, x_f32, h0, h1, y0_f32, y1_f32, batch, n_in, n0_out, n1_out);
        }
        false
    }

    pub fn matmul_pair_resident(
        x_f32: *const f32,
        h0: i64,
        h1: i64,
        y0_f32: *mut f32,
        y1_f32: *mut f32,
        batch: usize,
        n_in: usize,
        n0_out: usize,
        n1_out: usize,
    ) -> bool {
        matmul_pair_resident_on(0, x_f32, h0, h1, y0_f32, y1_f32, batch, n_in, n0_out, n1_out)
    }

    pub fn close_all() {
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.close_all {
                unsafe {
                    f();
                }
            }
        }
    }
}

pub struct BlackholeEngine {
    pub spec: BlackholeSpec,
    pub dev_id: i32,
}

impl BlackholeEngine {
    pub fn new(board: BlackholeBoard) -> Self {
        Self { spec: board.spec(), dev_id: 0 }
    }

    pub fn on_device(board: BlackholeBoard, dev_id: i32) -> Self {
        Self { spec: board.spec(), dev_id }
    }

    pub fn native_bridge_available(&self) -> bool {
        #[cfg(unix)]
        {
            load_native_ops().is_some()
        }
        #[cfg(not(unix))]
        {
            false
        }
    }

    pub fn native_metalium_active(&self) -> bool {
        #[cfg(unix)]
        {
            if let Some(ops) = load_native_ops() {
                return unsafe { (ops.has_metalium)() != 0 && (ops.device_count)() > self.dev_id };
            }
            false
        }
        #[cfg(not(unix))]
        {
            false
        }
    }

    pub fn matmul_bfp8_tiled(
        &self,
        a: &[f32],
        b_bfp8_tiles: &[u8],
        m: usize,
        k: usize,
        n: usize,
        fuse_silu: bool,
    ) -> Vec<f32> {
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            let mut c = vec![0.0f32; m * n];
            let rc = unsafe {
                (ops.matmul_bfp8_dev)(
                    self.dev_id,
                    a.as_ptr(),
                    b_bfp8_tiles.as_ptr(),
                    c.as_mut_ptr(),
                    m as i32,
                    k as i32,
                    n as i32,
                    if fuse_silu { 1 } else { 0 },
                )
            };
            if rc == 0 {
                return c;
            }
        }
        let b = decode_bfp8_tiles(b_bfp8_tiles, k, n);
        let mut c = vec![0.0f32; m * n];
        for i in 0..m {
            let a_row = &a[i * k..(i + 1) * k];
            let c_row = &mut c[i * n..(i + 1) * n];
            for p in 0..k {
                let av = bf16_to_f32(f32_to_bf16(a_row[p]));
                let b_row = &b[p * n..(p + 1) * n];
                for j in 0..n {
                    c_row[j] += av * b_row[j];
                }
            }
            if fuse_silu {
                for v in c_row.iter_mut() {
                    *v = silu(*v);
                }
            }
        }
        c
    }

    pub fn matmul_bfp4_tiled(
        &self,
        a: &[f32],
        b_bfp4_tiles: &[u8],
        m: usize,
        k: usize,
        n: usize,
        fuse_silu: bool,
    ) -> Vec<f32> {
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(fn4) = ops.matmul_bfp4_dev {
                let mut c = vec![0.0f32; m * n];
                let rc = unsafe {
                    fn4(
                        self.dev_id,
                        a.as_ptr(),
                        b_bfp4_tiles.as_ptr(),
                        c.as_mut_ptr(),
                        m as i32,
                        k as i32,
                        n as i32,
                        if fuse_silu { 1 } else { 0 },
                    )
                };
                if rc == 0 {
                    return c;
                }
            }
        }
        let b = decode_bfp4_tiles(b_bfp4_tiles, k, n);
        let mut c = vec![0.0f32; m * n];
        for i in 0..m {
            let a_row = &a[i * k..(i + 1) * k];
            let c_row = &mut c[i * n..(i + 1) * n];
            for p in 0..k {
                let av = bf16_to_f32(f32_to_bf16(a_row[p]));
                let b_row = &b[p * n..(p + 1) * n];
                for j in 0..n {
                    c_row[j] += av * b_row[j];
                }
            }
            if fuse_silu {
                for v in c_row.iter_mut() {
                    *v = silu(*v);
                }
            }
        }
        c
    }

    pub fn l1_sharded_matmul(
        &self,
        a: &[f32],
        b_sharded: &[u8],
        m: usize,
        k: usize,
        n: usize,
        fuse_silu: bool,
        fmt: L1WeightFormat,
    ) -> Vec<f32> {
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(fn_l1) = ops.l1_sharded_matmul_dev {
                let mut c = vec![0.0f32; m * n];
                let rc = unsafe {
                    fn_l1(
                        self.dev_id,
                        a.as_ptr(),
                        b_sharded.as_ptr(),
                        c.as_mut_ptr(),
                        m as i32,
                        k as i32,
                        n as i32,
                        if fuse_silu { 1 } else { 0 },
                        fmt as i32,
                        self.spec.tensix_cores_per_asic as i32,
                    )
                };
                if rc == 0 {
                    return c;
                }
            }
        }
        match fmt {
            L1WeightFormat::Bfp8 => self.matmul_bfp8_tiled(a, b_sharded, m, k, n, fuse_silu),
            L1WeightFormat::Bfp4 => self.matmul_bfp4_tiled(a, b_sharded, m, k, n, fuse_silu),
            L1WeightFormat::Q4_0 => {
                assert!(k % 32 == 0);
                let row_bytes = (k / 32) * 18;
                let mut c = vec![0.0f32; m * n];
                for i in 0..m {
                    let xr = &a[i * k..(i + 1) * k];
                    for j in 0..n {
                        let mut acc = q4_0_dot_row(&b_sharded[j * row_bytes..(j + 1) * row_bytes], xr);
                        if fuse_silu {
                            acc = silu(acc);
                        }
                        c[i * n + j] = acc;
                    }
                }
                c
            }
        }
    }

    pub fn rmsnorm_rope_tiled(
        &self,
        x: &mut [f32],
        weight: &[f32],
        cos_tab: Option<&[f32]>,
        sin_tab: Option<&[f32]>,
        seq: usize,
        dim: usize,
        head_dim: usize,
        eps: f32,
    ) {
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            let cp = cos_tab.map(|s| s.as_ptr()).unwrap_or(std::ptr::null());
            let sp = sin_tab.map(|s| s.as_ptr()).unwrap_or(std::ptr::null());
            let rc = unsafe {
                (ops.rmsnorm_rope_dev)(
                    self.dev_id,
                    x.as_mut_ptr(),
                    weight.as_ptr(),
                    cp,
                    sp,
                    seq as i32,
                    dim as i32,
                    head_dim as i32,
                    eps,
                )
            };
            if rc == 0 {
                return;
            }
        }
        let n_heads = dim / head_dim;
        let half = head_dim / 2;
        for s in 0..seq {
            let row = &mut x[s * dim..(s + 1) * dim];
            let mut ss = 0.0f32;
            for &v in row.iter() {
                ss += v * v;
            }
            let inv = 1.0 / (ss / dim as f32 + eps).sqrt();
            for i in 0..dim {
                row[i] = row[i] * inv * weight[i];
            }
            if let (Some(ct), Some(st)) = (cos_tab, sin_tab) {
                let cs = &ct[s * half..(s + 1) * half];
                let sn = &st[s * half..(s + 1) * half];
                for h in 0..n_heads {
                    let hr = &mut row[h * head_dim..(h + 1) * head_dim];
                    for i in 0..half {
                        let a = hr[i];
                        let b = hr[i + half];
                        hr[i] = a * cs[i] - b * sn[i];
                        hr[i + half] = b * cs[i] + a * sn[i];
                    }
                }
            }
        }
    }

    pub fn swiglu_tiled(&self, gate: &[f32], up: &[f32]) -> Vec<f32> {
        gate.iter().zip(up.iter()).map(|(&g, &u)| silu(g) * u).collect()
    }

    pub fn dstreamer_swiglu_split(&self, gate_up: &[f32], batch: usize, mlp_rank: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; batch * mlp_rank];
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.dstreamer_swiglu_dev {
                let rc = unsafe { f(self.dev_id, gate_up.as_ptr(), out.as_mut_ptr(), batch as i32, mlp_rank as i32) };
                if rc == 0 {
                    return out;
                }
            }
        }
        let r2 = 2 * mlp_rank;
        for t in 0..batch {
            let src = &gate_up[t * r2..(t + 1) * r2];
            let dst = &mut out[t * mlp_rank..(t + 1) * mlp_rank];
            for j in 0..mlp_rank {
                dst[j] = silu(src[j]) * src[mlp_rank + j];
            }
        }
        out
    }

    pub fn dstreamer_attn_f16(
        &self,
        q: &[f32],
        k_blk: &[f32],
        v_blk: &[f32],
        k_cache: Option<&[u16]>,
        v_cache: Option<&[u16]>,
        kv_len: usize,
        blk_len: usize,
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
        max_ctx: usize,
        attn_window: i32,
        ring_head: usize,
        ring_window: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; blk_len * n_head * head_dim];
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.dstreamer_attn_f16_dev {
                let kp = k_cache.map(|s| s.as_ptr()).unwrap_or(std::ptr::null());
                let vp = v_cache.map(|s| s.as_ptr()).unwrap_or(std::ptr::null());
                let rc = unsafe {
                    f(
                        self.dev_id,
                        q.as_ptr(),
                        k_blk.as_ptr(),
                        v_blk.as_ptr(),
                        kp,
                        vp,
                        out.as_mut_ptr(),
                        kv_len as i32,
                        blk_len as i32,
                        n_head as i32,
                        n_head_kv as i32,
                        head_dim as i32,
                        max_ctx as i32,
                        attn_window,
                        ring_head as i32,
                        ring_window as i32,
                    )
                };
                if rc == 0 {
                    return out;
                }
            }
        }
        let group = (n_head / n_head_kv).max(1);
        let scale = 1.0 / (head_dim as f32).sqrt();
        let causal_blk = attn_window < 0;
        let eff_win = if causal_blk { (-(attn_window + 1)) as usize } else { attn_window as usize };
        let lo = if eff_win > 0 && kv_len > eff_win { kv_len - eff_win } else { 0 };
        let mut acc = vec![0.0f32; head_dim];
        for t in 0..blk_len {
            for h in 0..n_head {
                let kh = h / group;
                let qh = &q[(t * n_head + h) * head_dim..(t * n_head + h + 1) * head_dim];
                acc.fill(0.0);
                let mut m = -1e30f32;
                let mut l = 0.0f32;
                if let (Some(kc), Some(vc)) = (k_cache, v_cache) {
                    let stride_ctx = if ring_window > 0 { ring_window } else { max_ctx };
                    for pos in lo..kv_len {
                        let phys_pos = if ring_window > 0 { (ring_head + pos) % ring_window } else { pos };
                        let base = (kh * stride_ctx + phys_pos) * head_dim;
                        let kp = &kc[base..base + head_dim];
                        let vp = &vc[base..base + head_dim];
                        let mut dot = 0.0f32;
                        for d in 0..head_dim {
                            dot += qh[d] * f16_to_f32(kp[d]);
                        }
                        dot *= scale;
                        let nm = m.max(dot);
                        let a = if m > -1e29 { (m - nm).exp() } else { 0.0 };
                        let b = (dot - nm).exp();
                        l = l * a + b;
                        m = nm;
                        for d in 0..head_dim {
                            acc[d] = acc[d] * a + b * f16_to_f32(vp[d]);
                        }
                    }
                }
                let j_end = if causal_blk { t + 1 } else { blk_len };
                for j in 0..j_end {
                    let base = (j * n_head_kv + kh) * head_dim;
                    let kp = &k_blk[base..base + head_dim];
                    let vp = &v_blk[base..base + head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += qh[d] * kp[d];
                    }
                    dot *= scale;
                    let nm = m.max(dot);
                    let a = if m > -1e29 { (m - nm).exp() } else { 0.0 };
                    let b = (dot - nm).exp();
                    l = l * a + b;
                    m = nm;
                    for d in 0..head_dim {
                        acc[d] = acc[d] * a + b * vp[d];
                    }
                }
                let inv = if l > 0.0 { 1.0 / l } else { 0.0 };
                let oh = &mut out[(t * n_head + h) * head_dim..(t * n_head + h + 1) * head_dim];
                for d in 0..head_dim {
                    oh[d] = acc[d] * inv;
                }
            }
        }
        out
    }

    pub fn dstreamer_attn_ring(
        &self,
        q: &[f32],
        k_blk: &[f32],
        v_blk: &[f32],
        ring: &CircularTapRing,
        blk_len: usize,
        n_head: usize,
        attn_window: i32,
    ) -> Vec<f32> {
        self.dstreamer_attn_f16(
            q,
            k_blk,
            v_blk,
            Some(&ring.k_buf),
            Some(&ring.v_buf),
            ring.valid_len,
            blk_len,
            n_head,
            ring.n_kv_heads,
            ring.head_dim,
            ring.window,
            attn_window,
            ring.ring_head(),
            ring.window,
        )
    }

    pub fn dstreamer_attn_tq(
        &self,
        q: &[f32],
        k_blk: &[f32],
        v_blk: &[f32],
        k_tq: Option<&[u32]>,
        v_tq: Option<&[u32]>,
        kv_len: usize,
        blk_len: usize,
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
        max_ctx: usize,
        attn_window: i32,
        tq_bits: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; blk_len * n_head * head_dim];
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.dstreamer_attn_tq_dev {
                let kp = k_tq.map(|s| s.as_ptr()).unwrap_or(std::ptr::null());
                let vp = v_tq.map(|s| s.as_ptr()).unwrap_or(std::ptr::null());
                let rc = unsafe {
                    f(
                        self.dev_id,
                        q.as_ptr(),
                        k_blk.as_ptr(),
                        v_blk.as_ptr(),
                        kp,
                        vp,
                        out.as_mut_ptr(),
                        kv_len as i32,
                        blk_len as i32,
                        n_head as i32,
                        n_head_kv as i32,
                        head_dim as i32,
                        max_ctx as i32,
                        attn_window,
                        tq_bits as i32,
                    )
                };
                if rc == 0 {
                    return out;
                }
            }
        }
        let _ = max_ctx;
        let group = (n_head / n_head_kv).max(1);
        let scale = 1.0 / (head_dim as f32).sqrt();
        let causal_blk = attn_window < 0;
        let eff_win = if causal_blk { (-(attn_window + 1)) as usize } else { attn_window as usize };
        let lo = if eff_win > 0 && kv_len > eff_win { kv_len - eff_win } else { 0 };
        let dl = head_dim >> 5;
        let kw = 1 + dl * (tq_bits + 1);
        let vw = 1 + dl * tq_bits;
        let cent: &[f32] = if tq_bits == 3 { &TQ3_CENTROIDS } else { &TQ4_CENTROIDS };
        let mut q1 = vec![0.0f32; head_dim];
        let mut q2 = vec![0.0f32; head_dim];
        let mut o_tq = vec![0.0f32; head_dim];
        let mut o_blk = vec![0.0f32; head_dim];
        for t in 0..blk_len {
            for h in 0..n_head {
                let kh = h / group;
                let qh = &q[(t * n_head + h) * head_dim..(t * n_head + h + 1) * head_dim];
                o_tq.fill(0.0);
                let mut m_tq = -1e30f32;
                let mut l_tq = 0.0f32;
                if let (Some(kt), Some(vt)) = (k_tq, v_tq) {
                    if kv_len > lo && (tq_bits == 3 || tq_bits == 4) {
                        for d in 0..head_dim {
                            q1[d] = qh[d] * scale * tq_sign(d, 0x51a7_c3d9);
                        }
                        fwht_pow2_inplace(&mut q1);
                        for d in 0..head_dim {
                            q2[d] = q1[d] * tq_sign(d, 0xa3f1_9b27);
                        }
                        fwht_pow2_inplace(&mut q2);
                        for pos in lo..kv_len {
                            let kp = &kt[(pos * n_head_kv + kh) * kw..];
                            let vp = &vt[(pos * n_head_kv + kh) * vw..];
                            let sk = f16_to_f32((kp[0] & 0xFFFF) as u16);
                            let sr = f16_to_f32(((kp[0] >> 16) & 0xFFFF) as u16);
                            let mut dm = 0.0f32;
                            let mut dr = 0.0f32;
                            for lane in 0..32 {
                                let lmask = 1u32 << lane;
                                for i in 0..dl {
                                    let d = lane * dl + i;
                                    let b0 = 1 + i * tq_bits;
                                    let mut idx = usize::from((kp[b0] & lmask) != 0)
                                        | (usize::from((kp[b0 + 1] & lmask) != 0) << 1)
                                        | (usize::from((kp[b0 + 2] & lmask) != 0) << 2);
                                    if tq_bits == 4 {
                                        idx |= usize::from((kp[b0 + 3] & lmask) != 0) << 3;
                                    }
                                    dm += q1[d] * cent[idx];
                                    let qs = kp[1 + dl * tq_bits + i];
                                    dr += if (qs & lmask) != 0 { q2[d] } else { -q2[d] };
                                }
                            }
                            let dot = sk * dm + sr * dr;
                            let nm = m_tq.max(dot);
                            let a = if m_tq > -1e29 { (m_tq - nm).exp() } else { 0.0 };
                            let b = (dot - nm).exp();
                            l_tq = l_tq * a + b;
                            m_tq = nm;
                            let sv = f16_to_f32((vp[0] & 0xFFFF) as u16);
                            let bsv = b * sv;
                            for lane in 0..32 {
                                let lmask = 1u32 << lane;
                                for i in 0..dl {
                                    let d = lane * dl + i;
                                    let b0 = 1 + i * tq_bits;
                                    let mut idx = usize::from((vp[b0] & lmask) != 0)
                                        | (usize::from((vp[b0 + 1] & lmask) != 0) << 1)
                                        | (usize::from((vp[b0 + 2] & lmask) != 0) << 2);
                                    if tq_bits == 4 {
                                        idx |= usize::from((vp[b0 + 3] & lmask) != 0) << 3;
                                    }
                                    o_tq[d] = o_tq[d] * a + bsv * cent[idx];
                                }
                            }
                        }
                        if l_tq > 0.0 {
                            fwht_pow2_inplace(&mut o_tq);
                            for d in 0..head_dim {
                                o_tq[d] *= tq_sign(d, 0x51a7_c3d9);
                            }
                        }
                    }
                }
                o_blk.fill(0.0);
                let mut m_blk = -1e30f32;
                let mut l_blk = 0.0f32;
                let j_end = if causal_blk { t + 1 } else { blk_len };
                for j in 0..j_end {
                    let kp = &k_blk[(j * n_head_kv + kh) * head_dim..(j * n_head_kv + kh + 1) * head_dim];
                    let vp = &v_blk[(j * n_head_kv + kh) * head_dim..(j * n_head_kv + kh + 1) * head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += qh[d] * kp[d];
                    }
                    dot *= scale;
                    let nm = m_blk.max(dot);
                    let a = if m_blk > -1e29 { (m_blk - nm).exp() } else { 0.0 };
                    let b = (dot - nm).exp();
                    l_blk = l_blk * a + b;
                    m_blk = nm;
                    for d in 0..head_dim {
                        o_blk[d] = o_blk[d] * a + b * vp[d];
                    }
                }
                let m = m_tq.max(m_blk);
                let w_tq = if l_tq > 0.0 { (m_tq - m).exp() } else { 0.0 };
                let w_blk = if l_blk > 0.0 { (m_blk - m).exp() } else { 0.0 };
                let denom = l_tq * w_tq + l_blk * w_blk;
                let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                let oh = &mut out[(t * n_head + h) * head_dim..(t * n_head + h + 1) * head_dim];
                for d in 0..head_dim {
                    oh[d] = (o_tq[d] * w_tq + o_blk[d] * w_blk) * inv;
                }
            }
        }
        out
    }

    pub fn dstreamer_gru_step_split(
        &self,
        ih_slot: &[f32],
        ih_emb: &[f32],
        hh: Option<&[f32]>,
        b_ih: Option<&[f32]>,
        b_hh: Option<&[f32]>,
        g_in: Option<&[f32]>,
        batch: usize,
        gru_hidden: usize,
    ) -> Vec<f32> {
        let mut g_out = vec![0.0f32; batch * gru_hidden];
        let has_hh = hh.is_some() && g_in.is_some();
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.dstreamer_gru_step_split_dev {
                let rc = unsafe {
                    f(
                        self.dev_id,
                        ih_slot.as_ptr(),
                        ih_emb.as_ptr(),
                        hh.map(|s| s.as_ptr()).unwrap_or(std::ptr::null()),
                        b_ih.map(|s| s.as_ptr()).unwrap_or(std::ptr::null()),
                        b_hh.map(|s| s.as_ptr()).unwrap_or(std::ptr::null()),
                        g_in.map(|s| s.as_ptr()).unwrap_or(std::ptr::null()),
                        g_out.as_mut_ptr(),
                        batch as i32,
                        gru_hidden as i32,
                        if has_hh { 1 } else { 0 },
                    )
                };
                if rc == 0 {
                    return g_out;
                }
            }
        }
        let g3 = 3 * gru_hidden;
        for t in 0..batch {
            let is0 = &ih_slot[t * g3..(t + 1) * g3];
            let ie0 = &ih_emb[t * g3..(t + 1) * g3];
            let hht = if has_hh { hh.map(|s| &s[t * g3..(t + 1) * g3]) } else { None };
            let gin = if has_hh { g_in.map(|s| &s[t * gru_hidden..(t + 1) * gru_hidden]) } else { None };
            let gout = &mut g_out[t * gru_hidden..(t + 1) * gru_hidden];
            for j in 0..gru_hidden {
                let ir = is0[j] + ie0[j] + b_ih.map(|b| b[j]).unwrap_or(0.0);
                let iz = is0[gru_hidden + j] + ie0[gru_hidden + j] + b_ih.map(|b| b[gru_hidden + j]).unwrap_or(0.0);
                let in_v = is0[2 * gru_hidden + j] + ie0[2 * gru_hidden + j] + b_ih.map(|b| b[2 * gru_hidden + j]).unwrap_or(0.0);
                let hr = b_hh.map(|b| b[j]).unwrap_or(0.0) + hht.map(|h| h[j]).unwrap_or(0.0);
                let hz = b_hh.map(|b| b[gru_hidden + j]).unwrap_or(0.0) + hht.map(|h| h[gru_hidden + j]).unwrap_or(0.0);
                let hn = b_hh.map(|b| b[2 * gru_hidden + j]).unwrap_or(0.0) + hht.map(|h| h[2 * gru_hidden + j]).unwrap_or(0.0);
                let gi = gin.map(|g| g[j]).unwrap_or(0.0);
                let r = sigmoid(ir + hr);
                let z = sigmoid(iz + hz);
                let n = (in_v + r * hn).tanh();
                gout[j] = (1.0 - z) * n + z * gi;
            }
        }
        g_out
    }

    pub fn dstreamer_shortlist_lm_head(
        &self,
        w_q4: Option<&[u8]>,
        w_bf16: Option<&[u16]>,
        x_f32: &[f32],
        cand_ids: &[i32],
        batch: usize,
        n_cand: usize,
        k_dim: usize,
        softcap: f32,
    ) -> (Vec<i32>, Vec<f32>) {
        let mut out_ids = vec![-1i32; batch * 2];
        let mut out_vals = vec![f32::NEG_INFINITY; batch * 2];
        let is_q4 = w_q4.is_some();
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.dstreamer_shortlist_lm_head_dev {
                let rc = unsafe {
                    f(
                        self.dev_id,
                        w_q4.map(|s| s.as_ptr()).unwrap_or(std::ptr::null()),
                        w_bf16.map(|s| s.as_ptr()).unwrap_or(std::ptr::null()),
                        if is_q4 { 1 } else { 0 },
                        x_f32.as_ptr(),
                        cand_ids.as_ptr(),
                        out_ids.as_mut_ptr(),
                        out_vals.as_mut_ptr(),
                        batch as i32,
                        n_cand as i32,
                        k_dim as i32,
                        softcap,
                    )
                };
                if rc == 0 {
                    return (out_ids, out_vals);
                }
            }
        }
        let q4_row_bytes = (k_dim / 32) * 18;
        for b in 0..batch {
            let x = &x_f32[b * k_dim..(b + 1) * k_dim];
            let cids = &cand_ids[b * n_cand..(b + 1) * n_cand];
            let mut best0 = -1i32;
            let mut best1 = -1i32;
            let mut v0 = f32::NEG_INFINITY;
            let mut v1 = f32::NEG_INFINITY;
            for &vid in cids {
                let vu = vid as usize;
                let mut score = if is_q4 {
                    let w = w_q4.unwrap();
                    q4_0_dot_row(&w[vu * q4_row_bytes..(vu + 1) * q4_row_bytes], x)
                } else if let Some(wb) = w_bf16 {
                    let wr = &wb[vu * k_dim..(vu + 1) * k_dim];
                    let mut s = 0.0f32;
                    for d in 0..k_dim {
                        s += bf16_to_f32(wr[d]) * x[d];
                    }
                    s
                } else {
                    0.0
                };
                if softcap > 0.0 {
                    score = softcap * (score / softcap).tanh();
                }
                if score > v0 {
                    v1 = v0;
                    best1 = best0;
                    v0 = score;
                    best0 = vid;
                } else if score > v1 {
                    v1 = score;
                    best1 = vid;
                }
            }
            out_ids[b * 2] = best0;
            out_ids[b * 2 + 1] = best1;
            out_vals[b * 2] = v0;
            out_vals[b * 2 + 1] = v1;
        }
        (out_ids, out_vals)
    }

    pub fn dstreamer_eviction_score(
        &self,
        router_probs: &[f32],
        load_costs: &[f32],
        expected_accept_len: f32,
    ) -> Vec<f32> {
        let n_exp = router_probs.len().min(load_costs.len());
        let mut out = vec![0.0f32; n_exp];
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.dstreamer_eviction_score_dev {
                let rc = unsafe {
                    f(
                        self.dev_id,
                        router_probs.as_ptr(),
                        load_costs.as_ptr(),
                        expected_accept_len,
                        out.as_mut_ptr(),
                        n_exp as i32,
                    )
                };
                if rc == 0 {
                    return out;
                }
            }
        }
        for e in 0..n_exp {
            let denom = 1.0 + load_costs[e].max(0.0);
            out[e] = (router_probs[e] * expected_accept_len) / denom;
        }
        out
    }

    pub fn gdn_conv_silu(
        &self,
        qkv: &[f32],
        conv_w: &[f32],
        conv_state: &mut [f32],
        conv_dim: usize,
        d_conv: usize,
        batch: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; batch * conv_dim];
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.gdn_conv_silu_dev {
                let rc = unsafe {
                    f(
                        self.dev_id,
                        qkv.as_ptr(),
                        conv_w.as_ptr(),
                        conv_state.as_mut_ptr(),
                        out.as_mut_ptr(),
                        conv_dim as i32,
                        d_conv as i32,
                        batch as i32,
                    )
                };
                if rc == 0 {
                    return out;
                }
            }
        }
        let hist = d_conv.saturating_sub(1);
        for t in 0..batch {
            let xt = &qkv[t * conv_dim..(t + 1) * conv_dim];
            let yt = &mut out[t * conv_dim..(t + 1) * conv_dim];
            for c in 0..conv_dim {
                let wc = &conv_w[c * d_conv..(c + 1) * d_conv];
                let st = &mut conv_state[c * hist..(c + 1) * hist];
                let mut acc = 0.0f32;
                for k in 0..hist {
                    acc += st[k] * wc[k];
                }
                acc += xt[c] * wc[hist];
                for k in 0..hist.saturating_sub(1) {
                    st[k] = st[k + 1];
                }
                if hist > 0 {
                    st[hist - 1] = xt[c];
                }
                yt[c] = silu(acc);
            }
        }
        out
    }

    pub fn gdn_recur_norm_gate(
        &self,
        qkv_conv: &[f32],
        z: &[f32],
        alpha: &[f32],
        beta: &[f32],
        ssm_a: &[f32],
        ssm_dt: &[f32],
        ssm_norm: &[f32],
        ssm_state: &mut [f32],
        n_k_heads: usize,
        n_v_heads: usize,
        head_dim: usize,
        batch: usize,
        eps: f32,
    ) -> Vec<f32> {
        let v_dim = n_v_heads * head_dim;
        let mut out = vec![0.0f32; batch * v_dim];
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.gdn_recur_norm_gate_dev {
                let rc = unsafe {
                    f(
                        self.dev_id,
                        qkv_conv.as_ptr(),
                        z.as_ptr(),
                        alpha.as_ptr(),
                        beta.as_ptr(),
                        ssm_a.as_ptr(),
                        ssm_dt.as_ptr(),
                        ssm_norm.as_ptr(),
                        ssm_state.as_mut_ptr(),
                        out.as_mut_ptr(),
                        n_k_heads as i32,
                        n_v_heads as i32,
                        head_dim as i32,
                        batch as i32,
                        eps,
                    )
                };
                if rc == 0 {
                    return out;
                }
            }
        }
        let k_dim = n_k_heads * head_dim;
        let qkv_dim = k_dim * 2 + v_dim;
        let rep = (n_v_heads / n_k_heads.max(1)).max(1);
        let q_scale = 1.0 / (head_dim as f32).sqrt();
        let mut qn = vec![0.0f32; head_dim];
        let mut kn = vec![0.0f32; head_dim];
        let mut yv = vec![0.0f32; head_dim];
        for t in 0..batch {
            let row = &qkv_conv[t * qkv_dim..(t + 1) * qkv_dim];
            let q_all = &row[..k_dim];
            let k_all = &row[k_dim..2 * k_dim];
            let v_all = &row[2 * k_dim..];
            let z_t = &z[t * v_dim..(t + 1) * v_dim];
            let a_t = &alpha[t * n_v_heads..(t + 1) * n_v_heads];
            let b_t = &beta[t * n_v_heads..(t + 1) * n_v_heads];
            let out_t = &mut out[t * v_dim..(t + 1) * v_dim];
            for vh in 0..n_v_heads {
                let kh = vh / rep;
                let qh = &q_all[kh * head_dim..(kh + 1) * head_dim];
                let khp = &k_all[kh * head_dim..(kh + 1) * head_dim];
                let vhp = &v_all[vh * head_dim..(vh + 1) * head_dim];
                let mut qss = 0.0f64;
                let mut kss = 0.0f64;
                for d in 0..head_dim {
                    qss += (qh[d] as f64) * (qh[d] as f64);
                    kss += (khp[d] as f64) * (khp[d] as f64);
                }
                let qinv = q_scale / ((qss as f32) + 1e-6).sqrt();
                let kinv = 1.0 / ((kss as f32) + 1e-6).sqrt();
                for d in 0..head_dim {
                    qn[d] = qh[d] * qinv;
                    kn[d] = khp[d] * kinv;
                }
                let g = (ssm_a[vh] * softplus(a_t[vh] + ssm_dt[vh])).exp();
                let bet = sigmoid(b_t[vh]);
                let s_mat = &mut ssm_state[vh * head_dim * head_dim..(vh + 1) * head_dim * head_dim];
                for i in 0..head_dim {
                    let sr = &mut s_mat[i * head_dim..(i + 1) * head_dim];
                    let mut pred = 0.0f32;
                    for j in 0..head_dim {
                        sr[j] *= g;
                        pred += sr[j] * kn[j];
                    }
                    let delta = bet * (vhp[i] - pred);
                    let mut y = 0.0f32;
                    for j in 0..head_dim {
                        sr[j] += delta * kn[j];
                        y += sr[j] * qn[j];
                    }
                    yv[i] = y;
                }
                let mut yss = 0.0f32;
                for &v in &yv {
                    yss += v * v;
                }
                let yinv = 1.0 / (yss / head_dim as f32 + eps).sqrt();
                let oh = &mut out_t[vh * head_dim..(vh + 1) * head_dim];
                let zh = &z_t[vh * head_dim..(vh + 1) * head_dim];
                for d in 0..head_dim {
                    oh[d] = (yv[d] * yinv * ssm_norm[d]) * silu(zh[d]);
                }
            }
        }
        out
    }

    pub fn moe_route_topk(
        &self,
        logits: &[f32],
        bias: Option<&[f32]>,
        n_exp: usize,
        topk: usize,
        batch: usize,
        use_sigmoid: i32,
        norm_topk: bool,
        scale: f32,
    ) -> (Vec<i32>, Vec<f32>) {
        let mut out_itop = vec![0i32; batch * topk];
        let mut out_wtop = vec![0.0f32; batch * topk];
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.moe_route_topk_dev {
                let rc = unsafe {
                    f(
                        self.dev_id,
                        logits.as_ptr(),
                        bias.map(|b| b.as_ptr()).unwrap_or(std::ptr::null()),
                        out_itop.as_mut_ptr(),
                        out_wtop.as_mut_ptr(),
                        n_exp as i32,
                        topk as i32,
                        batch as i32,
                        use_sigmoid,
                        if norm_topk { 1 } else { 0 },
                        scale,
                    )
                };
                if rc == 0 {
                    return (out_itop, out_wtop);
                }
            }
        }
        let mut probs = vec![0.0f32; n_exp];
        let mut idx: Vec<usize> = (0..n_exp).collect();
        for t in 0..batch {
            let lt = &logits[t * n_exp..(t + 1) * n_exp];
            if use_sigmoid == 2 {
                for e in 0..n_exp {
                    probs[e] = softplus(lt[e]).max(0.0).sqrt();
                }
            } else if use_sigmoid != 0 {
                for e in 0..n_exp {
                    probs[e] = sigmoid(lt[e]);
                }
            } else {
                let mx = lt.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut se = 0.0f32;
                for e in 0..n_exp {
                    probs[e] = (lt[e] - mx).exp();
                    se += probs[e];
                }
                let inv = if se > 0.0 { 1.0 / se } else { 0.0 };
                for p in &mut probs {
                    *p *= inv;
                }
            }
            for (i, slot) in idx.iter_mut().enumerate() {
                *slot = i;
            }
            idx.sort_by(|&a, &b| {
                let va = probs[a] + bias.map(|bs| bs[a]).unwrap_or(0.0);
                let vb = probs[b] + bias.map(|bs| bs[b]).unwrap_or(0.0);
                vb.total_cmp(&va)
            });
            let mut wsum = 0.0f32;
            for k in 0..topk {
                out_itop[t * topk + k] = idx[k] as i32;
                out_wtop[t * topk + k] = probs[idx[k]];
                wsum += probs[idx[k]];
            }
            if norm_topk && wsum > 0.0 {
                for k in 0..topk {
                    out_wtop[t * topk + k] = (out_wtop[t * topk + k] / wsum) * scale;
                }
            } else if (scale - 1.0).abs() > 1e-12 {
                for k in 0..topk {
                    out_wtop[t * topk + k] *= scale;
                }
            }
        }
        (out_itop, out_wtop)
    }

    pub fn moe_q4_ffn(
        &self,
        x: &[f32],
        w_gate_exps: &[u8],
        w_up_exps: &[u8],
        w_down_exps: &[u8],
        itop: &[i32],
        wtop: &[f32],
        n_exp: usize,
        topk: usize,
        batch: usize,
        d_model: usize,
        d_ff: usize,
        fmt: MoeWeightFormat,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; batch * d_model];
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.moe_q4_ffn_dev {
                let rc = unsafe {
                    f(
                        self.dev_id,
                        x.as_ptr(),
                        w_gate_exps.as_ptr(),
                        w_up_exps.as_ptr(),
                        w_down_exps.as_ptr(),
                        itop.as_ptr(),
                        wtop.as_ptr(),
                        out.as_mut_ptr(),
                        n_exp as i32,
                        topk as i32,
                        batch as i32,
                        d_model as i32,
                        d_ff as i32,
                        fmt as i32,
                    )
                };
                if rc == 0 {
                    return out;
                }
            }
        }
        let mut act = vec![0.0f32; d_ff];
        if fmt == MoeWeightFormat::Bfp4 {
            let kt_m = (d_model + 31) / 32;
            let nt_ff = (d_ff + 31) / 32;
            let kt_ff = (d_ff + 31) / 32;
            let nt_m = (d_model + 31) / 32;
            let gu_exp_bytes = kt_m * nt_ff * 576;
            let dn_exp_bytes = kt_ff * nt_m * 576;
            for t in 0..batch {
                let xt = &x[t * d_model..(t + 1) * d_model];
                let ot = &mut out[t * d_model..(t + 1) * d_model];
                for k in 0..topk {
                    let ex = itop[t * topk + k] as usize;
                    let wt = wtop[t * topk + k];
                    if ex >= n_exp {
                        continue;
                    }
                    let g = self.matmul_bfp4_tiled(xt, &w_gate_exps[ex * gu_exp_bytes..(ex + 1) * gu_exp_bytes], 1, d_model, d_ff, true);
                    let u = self.matmul_bfp4_tiled(xt, &w_up_exps[ex * gu_exp_bytes..(ex + 1) * gu_exp_bytes], 1, d_model, d_ff, false);
                    for j in 0..d_ff {
                        act[j] = g[j] * u[j];
                    }
                    let d = self.matmul_bfp4_tiled(&act, &w_down_exps[ex * dn_exp_bytes..(ex + 1) * dn_exp_bytes], 1, d_ff, d_model, false);
                    for j in 0..d_model {
                        ot[j] += wt * d[j];
                    }
                }
            }
            return out;
        }
        let gu_row_bytes = (d_model / 32) * 18;
        let dn_row_bytes = (d_ff / 32) * 18;
        let gu_exp_bytes = d_ff * gu_row_bytes;
        let dn_exp_bytes = d_model * dn_row_bytes;
        for t in 0..batch {
            let xt = &x[t * d_model..(t + 1) * d_model];
            let ot = &mut out[t * d_model..(t + 1) * d_model];
            for k in 0..topk {
                let ex = itop[t * topk + k] as usize;
                let wt = wtop[t * topk + k];
                if ex >= n_exp {
                    continue;
                }
                let wg = &w_gate_exps[ex * gu_exp_bytes..(ex + 1) * gu_exp_bytes];
                let wu = &w_up_exps[ex * gu_exp_bytes..(ex + 1) * gu_exp_bytes];
                let wd = &w_down_exps[ex * dn_exp_bytes..(ex + 1) * dn_exp_bytes];
                for j in 0..d_ff {
                    let gv = if fmt == MoeWeightFormat::JangHt {
                        janght_dot_row(&wg[j * gu_row_bytes..(j + 1) * gu_row_bytes], xt)
                    } else {
                        q4_0_dot_row(&wg[j * gu_row_bytes..(j + 1) * gu_row_bytes], xt)
                    };
                    let uv = if fmt == MoeWeightFormat::JangHt {
                        janght_dot_row(&wu[j * gu_row_bytes..(j + 1) * gu_row_bytes], xt)
                    } else {
                        q4_0_dot_row(&wu[j * gu_row_bytes..(j + 1) * gu_row_bytes], xt)
                    };
                    act[j] = silu(gv) * uv;
                }
                for j in 0..d_model {
                    let dv = if fmt == MoeWeightFormat::JangHt {
                        janght_dot_row(&wd[j * dn_row_bytes..(j + 1) * dn_row_bytes], &act)
                    } else {
                        q4_0_dot_row(&wd[j * dn_row_bytes..(j + 1) * dn_row_bytes], &act)
                    };
                    ot[j] += wt * dv;
                }
            }
        }
        out
    }

    pub fn tq_pack_kv(
        &self,
        k_in: &[f32],
        v_in: &[f32],
        n_tokens: usize,
        n_head_kv: usize,
        head_dim: usize,
        tq_bits: usize,
    ) -> (Vec<u32>, Vec<u32>) {
        assert!(tq_bits == 3 || tq_bits == 4);
        assert!(head_dim % 32 == 0);
        let dl = head_dim >> 5;
        let kw = 1 + dl * (tq_bits + 1);
        let vw = 1 + dl * tq_bits;
        let mut k_tq = vec![0u32; n_tokens * n_head_kv * kw];
        let mut v_tq = vec![0u32; n_tokens * n_head_kv * vw];
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.tq_pack_kv_dev {
                let rc = unsafe {
                    f(
                        self.dev_id,
                        k_in.as_ptr(),
                        v_in.as_ptr(),
                        k_tq.as_mut_ptr(),
                        v_tq.as_mut_ptr(),
                        n_tokens as i32,
                        n_head_kv as i32,
                        head_dim as i32,
                        tq_bits as i32,
                    )
                };
                if rc == 0 {
                    return (k_tq, v_tq);
                }
            }
        }
        let cent: &[f32] = if tq_bits == 3 { &TQ3_CENTROIDS } else { &TQ4_CENTROIDS };
        let mut buf = vec![0.0f32; head_dim];
        let mut res = vec![0.0f32; head_dim];
        for t in 0..n_tokens {
            for kh in 0..n_head_kv {
                let kin = &k_in[(t * n_head_kv + kh) * head_dim..(t * n_head_kv + kh + 1) * head_dim];
                let vin = &v_in[(t * n_head_kv + kh) * head_dim..(t * n_head_kv + kh + 1) * head_dim];
                let kp = &mut k_tq[(t * n_head_kv + kh) * kw..(t * n_head_kv + kh + 1) * kw];
                let vp = &mut v_tq[(t * n_head_kv + kh) * vw..(t * n_head_kv + kh + 1) * vw];

                for d in 0..head_dim {
                    buf[d] = kin[d] * tq_sign(d, 0x51a7_c3d9);
                }
                fwht_pow2_inplace(&mut buf);
                let sk = (buf.iter().map(|v| v * v).sum::<f32>() / head_dim as f32).sqrt();
                let inv_sk = if sk > 1e-12 { 1.0 / sk } else { 0.0 };
                for lane in 0..32 {
                    let lmask = 1u32 << lane;
                    for i in 0..dl {
                        let d = lane * dl + i;
                        let z = buf[d] * inv_sk;
                        let mut best = 0usize;
                        let mut bd = (z - cent[0]).abs();
                        for (c, &cv) in cent.iter().enumerate().skip(1) {
                            let dist = (z - cv).abs();
                            if dist < bd {
                                bd = dist;
                                best = c;
                            }
                        }
                        let b0 = 1 + i * tq_bits;
                        for bit in 0..tq_bits {
                            if (best & (1 << bit)) != 0 {
                                kp[b0 + bit] |= lmask;
                            }
                        }
                        res[d] = buf[d] - sk * cent[best];
                    }
                }
                for d in 0..head_dim {
                    res[d] *= tq_sign(d, 0xa3f1_9b27);
                }
                fwht_pow2_inplace(&mut res);
                let sr = res.iter().map(|v| v.abs()).sum::<f32>() / head_dim as f32;
                for lane in 0..32 {
                    let lmask = 1u32 << lane;
                    for i in 0..dl {
                        let d = lane * dl + i;
                        if res[d] >= 0.0 {
                            kp[1 + dl * tq_bits + i] |= lmask;
                        }
                    }
                }
                kp[0] = (f32_to_f16(sk) as u32) | ((f32_to_f16(sr) as u32) << 16);

                for d in 0..head_dim {
                    buf[d] = vin[d] * tq_sign(d, 0x51a7_c3d9);
                }
                fwht_pow2_inplace(&mut buf);
                let sv = (buf.iter().map(|v| v * v).sum::<f32>() / head_dim as f32).sqrt();
                let inv_sv = if sv > 1e-12 { 1.0 / sv } else { 0.0 };
                for lane in 0..32 {
                    let lmask = 1u32 << lane;
                    for i in 0..dl {
                        let d = lane * dl + i;
                        let z = buf[d] * inv_sv;
                        let mut best = 0usize;
                        let mut bd = (z - cent[0]).abs();
                        for (c, &cv) in cent.iter().enumerate().skip(1) {
                            let dist = (z - cv).abs();
                            if dist < bd {
                                bd = dist;
                                best = c;
                            }
                        }
                        let b0 = 1 + i * tq_bits;
                        for bit in 0..tq_bits {
                            if (best & (1 << bit)) != 0 {
                                vp[b0 + bit] |= lmask;
                            }
                        }
                    }
                }
                vp[0] = f32_to_f16(sv) as u32;
            }
        }
        (k_tq, v_tq)
    }

    pub fn tq_unpack_kv(
        &self,
        k_tq: &[u32],
        v_tq: &[u32],
        n_tokens: usize,
        n_head_kv: usize,
        head_dim: usize,
        tq_bits: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        assert!(tq_bits == 3 || tq_bits == 4);
        assert!(head_dim % 32 == 0);
        let mut k_out = vec![0.0f32; n_tokens * n_head_kv * head_dim];
        let mut v_out = vec![0.0f32; n_tokens * n_head_kv * head_dim];
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.tq_unpack_kv_dev {
                let rc = unsafe {
                    f(
                        self.dev_id,
                        k_tq.as_ptr(),
                        v_tq.as_ptr(),
                        k_out.as_mut_ptr(),
                        v_out.as_mut_ptr(),
                        n_tokens as i32,
                        n_head_kv as i32,
                        head_dim as i32,
                        tq_bits as i32,
                    )
                };
                if rc == 0 {
                    return (k_out, v_out);
                }
            }
        }
        let dl = head_dim >> 5;
        let kw = 1 + dl * (tq_bits + 1);
        let vw = 1 + dl * tq_bits;
        let cent: &[f32] = if tq_bits == 3 { &TQ3_CENTROIDS } else { &TQ4_CENTROIDS };
        let mut buf = vec![0.0f32; head_dim];
        let mut res = vec![0.0f32; head_dim];
        for t in 0..n_tokens {
            for kh in 0..n_head_kv {
                let kp = &k_tq[(t * n_head_kv + kh) * kw..(t * n_head_kv + kh + 1) * kw];
                let vp = &v_tq[(t * n_head_kv + kh) * vw..(t * n_head_kv + kh + 1) * vw];
                let ko = &mut k_out[(t * n_head_kv + kh) * head_dim..(t * n_head_kv + kh + 1) * head_dim];
                let vo = &mut v_out[(t * n_head_kv + kh) * head_dim..(t * n_head_kv + kh + 1) * head_dim];

                let sk = f16_to_f32((kp[0] & 0xFFFF) as u16);
                let sr = f16_to_f32(((kp[0] >> 16) & 0xFFFF) as u16);
                for lane in 0..32 {
                    let lmask = 1u32 << lane;
                    for i in 0..dl {
                        let d = lane * dl + i;
                        let b0 = 1 + i * tq_bits;
                        let mut idx = usize::from((kp[b0] & lmask) != 0)
                            | (usize::from((kp[b0 + 1] & lmask) != 0) << 1)
                            | (usize::from((kp[b0 + 2] & lmask) != 0) << 2);
                        if tq_bits == 4 {
                            idx |= usize::from((kp[b0 + 3] & lmask) != 0) << 3;
                        }
                        buf[d] = sk * cent[idx];
                        let qs = kp[1 + dl * tq_bits + i];
                        res[d] = if (qs & lmask) != 0 { sr } else { -sr };
                    }
                }
                fwht_pow2_inplace(&mut res);
                for d in 0..head_dim {
                    buf[d] += res[d] * tq_sign(d, 0xa3f1_9b27);
                }
                fwht_pow2_inplace(&mut buf);
                for d in 0..head_dim {
                    ko[d] = buf[d] * tq_sign(d, 0x51a7_c3d9);
                }

                let sv = f16_to_f32((vp[0] & 0xFFFF) as u16);
                for lane in 0..32 {
                    let lmask = 1u32 << lane;
                    for i in 0..dl {
                        let d = lane * dl + i;
                        let b0 = 1 + i * tq_bits;
                        let mut idx = usize::from((vp[b0] & lmask) != 0)
                            | (usize::from((vp[b0 + 1] & lmask) != 0) << 1)
                            | (usize::from((vp[b0 + 2] & lmask) != 0) << 2);
                        if tq_bits == 4 {
                            idx |= usize::from((vp[b0 + 3] & lmask) != 0) << 3;
                        }
                        buf[d] = sv * cent[idx];
                    }
                }
                fwht_pow2_inplace(&mut buf);
                for d in 0..head_dim {
                    vo[d] = buf[d] * tq_sign(d, 0x51a7_c3d9);
                }
            }
        }
        (k_out, v_out)
    }

    pub fn tq_paged_attn(
        &self,
        q: &[f32],
        k_tq_pages: &[u32],
        v_tq_pages: &[u32],
        page_table: &[i32],
        tree_mask: Option<&[i32]>,
        seq_q: usize,
        seq_kv: usize,
        page_size: usize,
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
        tq_bits: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; seq_q * n_head * head_dim];
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.tq_paged_attn_dev {
                let rc = unsafe {
                    f(
                        self.dev_id,
                        q.as_ptr(),
                        k_tq_pages.as_ptr(),
                        v_tq_pages.as_ptr(),
                        page_table.as_ptr(),
                        tree_mask.map(|m| m.as_ptr()).unwrap_or(std::ptr::null()),
                        out.as_mut_ptr(),
                        seq_q as i32,
                        seq_kv as i32,
                        page_size as i32,
                        n_head as i32,
                        n_head_kv as i32,
                        head_dim as i32,
                        tq_bits as i32,
                        if tree_mask.is_some() { 1 } else { 0 },
                    )
                };
                if rc == 0 {
                    return out;
                }
            }
        }
        let group = (n_head / n_head_kv).max(1);
        let scale = 1.0 / (head_dim as f32).sqrt();
        let dl = head_dim >> 5;
        let kw = 1 + dl * (tq_bits + 1);
        let vw = 1 + dl * tq_bits;
        let cent: &[f32] = if tq_bits == 3 { &TQ3_CENTROIDS } else { &TQ4_CENTROIDS };
        let mut q1 = vec![0.0f32; head_dim];
        let mut q2 = vec![0.0f32; head_dim];
        let mut acc = vec![0.0f32; head_dim];
        for qi in 0..seq_q {
            for h in 0..n_head {
                let kh = h / group;
                let qh = &q[(qi * n_head + h) * head_dim..(qi * n_head + h + 1) * head_dim];
                for d in 0..head_dim {
                    q1[d] = qh[d] * scale * tq_sign(d, 0x51a7_c3d9);
                }
                fwht_pow2_inplace(&mut q1);
                for d in 0..head_dim {
                    q2[d] = q1[d] * tq_sign(d, 0xa3f1_9b27);
                }
                fwht_pow2_inplace(&mut q2);
                acc.fill(0.0);
                let mut m = -1e30f32;
                let mut l = 0.0f32;
                for pos in 0..seq_kv {
                    if let Some(mask) = tree_mask {
                        if mask[qi * seq_kv + pos] == 0 {
                            continue;
                        }
                    }
                    let logical_page = pos / page_size;
                    let off_in_page = pos % page_size;
                    let phys_page = page_table[logical_page] as usize;
                    let phys_tok = phys_page * page_size + off_in_page;
                    let kp = &k_tq_pages[(phys_tok * n_head_kv + kh) * kw..];
                    let vp = &v_tq_pages[(phys_tok * n_head_kv + kh) * vw..];
                    let sk = f16_to_f32((kp[0] & 0xFFFF) as u16);
                    let sr = f16_to_f32(((kp[0] >> 16) & 0xFFFF) as u16);
                    let mut dm = 0.0f32;
                    let mut dr = 0.0f32;
                    for lane in 0..32 {
                        let lmask = 1u32 << lane;
                        for i in 0..dl {
                            let d = lane * dl + i;
                            let b0 = 1 + i * tq_bits;
                            let mut idx = usize::from((kp[b0] & lmask) != 0)
                                | (usize::from((kp[b0 + 1] & lmask) != 0) << 1)
                                | (usize::from((kp[b0 + 2] & lmask) != 0) << 2);
                            if tq_bits == 4 {
                                idx |= usize::from((kp[b0 + 3] & lmask) != 0) << 3;
                            }
                            dm += q1[d] * cent[idx];
                            let qs = kp[1 + dl * tq_bits + i];
                            dr += if (qs & lmask) != 0 { q2[d] } else { -q2[d] };
                        }
                    }
                    let dot = sk * dm + sr * dr;
                    let nm = m.max(dot);
                    let a = if m > -1e29 { (m - nm).exp() } else { 0.0 };
                    let b = (dot - nm).exp();
                    l = l * a + b;
                    m = nm;
                    let sv = f16_to_f32((vp[0] & 0xFFFF) as u16);
                    let bsv = b * sv;
                    for lane in 0..32 {
                        let lmask = 1u32 << lane;
                        for i in 0..dl {
                            let d = lane * dl + i;
                            let b0 = 1 + i * tq_bits;
                            let mut idx = usize::from((vp[b0] & lmask) != 0)
                                | (usize::from((vp[b0 + 1] & lmask) != 0) << 1)
                                | (usize::from((vp[b0 + 2] & lmask) != 0) << 2);
                            if tq_bits == 4 {
                                idx |= usize::from((vp[b0 + 3] & lmask) != 0) << 3;
                            }
                            acc[d] = acc[d] * a + bsv * cent[idx];
                        }
                    }
                }
                let oh = &mut out[(qi * n_head + h) * head_dim..(qi * n_head + h + 1) * head_dim];
                if l > 0.0 {
                    fwht_pow2_inplace(&mut acc);
                    let inv = 1.0 / l;
                    for d in 0..head_dim {
                        oh[d] = acc[d] * tq_sign(d, 0x51a7_c3d9) * inv;
                    }
                }
            }
        }
        out
    }

    pub fn swa_softcap_attn(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        gate: Option<&[f32]>,
        seq_q: usize,
        seq_kv: usize,
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
        swa_window: usize,
        is_global_nope: bool,
        softcap: f32,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; seq_q * n_head * head_dim];
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            if let Some(f) = ops.swa_softcap_attn_dev {
                let rc = unsafe {
                    f(
                        self.dev_id,
                        q.as_ptr(),
                        k.as_ptr(),
                        v.as_ptr(),
                        gate.map(|g| g.as_ptr()).unwrap_or(std::ptr::null()),
                        out.as_mut_ptr(),
                        seq_q as i32,
                        seq_kv as i32,
                        n_head as i32,
                        n_head_kv as i32,
                        head_dim as i32,
                        swa_window as i32,
                        if is_global_nope { 1 } else { 0 },
                        softcap,
                        if gate.is_some() { 1 } else { 0 },
                    )
                };
                if rc == 0 {
                    return out;
                }
            }
        }
        let group = (n_head / n_head_kv).max(1);
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut acc = vec![0.0f32; head_dim];
        for qi in 0..seq_q {
            let q_pos = seq_kv - seq_q + qi;
            let kv_end = (q_pos + 1).min(seq_kv);
            let kv_start = if !is_global_nope && swa_window > 0 && kv_end > swa_window {
                kv_end - swa_window
            } else {
                0
            };
            for h in 0..n_head {
                let kh = h / group;
                let qh = &q[(qi * n_head + h) * head_dim..(qi * n_head + h + 1) * head_dim];
                acc.fill(0.0);
                let mut m = -1e30f32;
                let mut l = 0.0f32;
                for kj in kv_start..kv_end {
                    let khp = &k[(kj * n_head_kv + kh) * head_dim..(kj * n_head_kv + kh + 1) * head_dim];
                    let vhp = &v[(kj * n_head_kv + kh) * head_dim..(kj * n_head_kv + kh + 1) * head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += qh[d] * khp[d];
                    }
                    let mut sc = dot * scale;
                    if softcap > 0.0 {
                        sc = softcap * (sc / softcap).tanh();
                    }
                    let nm = m.max(sc);
                    let a = if m > -1e29 { (m - nm).exp() } else { 0.0 };
                    let b = (sc - nm).exp();
                    l = l * a + b;
                    m = nm;
                    for d in 0..head_dim {
                        acc[d] = acc[d] * a + b * vhp[d];
                    }
                }
                let inv = if l > 0.0 { 1.0 / l } else { 0.0 };
                let oh = &mut out[(qi * n_head + h) * head_dim..(qi * n_head + h + 1) * head_dim];
                let gh = gate.map(|g| &g[(qi * n_head + h) * head_dim..(qi * n_head + h + 1) * head_dim]);
                for d in 0..head_dim {
                    let mut val = acc[d] * inv;
                    if let Some(gr) = gh {
                        val *= sigmoid(gr[d]);
                    }
                    oh[d] = val;
                }
            }
        }
        out
    }

    pub fn sdpa_tiled(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        seq_q: usize,
        seq_kv: usize,
        head_dim: usize,
        causal: bool,
    ) -> Vec<f32> {
        #[cfg(unix)]
        if let Some(ops) = load_native_ops() {
            let mut out = vec![0.0f32; seq_q * head_dim];
            let rc = unsafe {
                (ops.sdpa_dev)(
                    self.dev_id,
                    q.as_ptr(),
                    k.as_ptr(),
                    v.as_ptr(),
                    out.as_mut_ptr(),
                    seq_q as i32,
                    seq_kv as i32,
                    head_dim as i32,
                    if causal { 1 } else { 0 },
                )
            };
            if rc == 0 {
                return out;
            }
        }
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut out = vec![0.0f32; seq_q * head_dim];
        let tile_kv = 32usize;
        for qi in 0..seq_q {
            let q_row = &q[qi * head_dim..(qi + 1) * head_dim];
            let mut m_run = f32::NEG_INFINITY;
            let mut l_run = 0.0f32;
            let mut acc = vec![0.0f32; head_dim];
            let kv_end = if causal { (qi + 1).min(seq_kv) } else { seq_kv };
            let mut kb = 0usize;
            while kb < kv_end {
                let ke = (kb + tile_kv).min(kv_end);
                let mut scores = Vec::with_capacity(ke - kb);
                let mut m_blk = f32::NEG_INFINITY;
                for kj in kb..ke {
                    let k_row = &k[kj * head_dim..(kj + 1) * head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_row[d] * k_row[d];
                    }
                    let sc = dot * scale;
                    if sc > m_blk {
                        m_blk = sc;
                    }
                    scores.push(sc);
                }
                let m_new = m_run.max(m_blk);
                let alpha = if m_run.is_finite() { (m_run - m_new).exp() } else { 0.0 };
                l_run *= alpha;
                for a in acc.iter_mut() {
                    *a *= alpha;
                }
                for (idx, &sc) in scores.iter().enumerate() {
                    let p = (sc - m_new).exp();
                    l_run += p;
                    let v_row = &v[(kb + idx) * head_dim..(kb + idx + 1) * head_dim];
                    for d in 0..head_dim {
                        acc[d] += p * v_row[d];
                    }
                }
                m_run = m_new;
                kb = ke;
            }
            let inv_l = if l_run > 0.0 { 1.0 / l_run } else { 0.0 };
            let o_row = &mut out[qi * head_dim..(qi + 1) * head_dim];
            for d in 0..head_dim {
                o_row[d] = acc[d] * inv_l;
            }
        }
        out
    }

    pub fn fwht16_inplace(block: &mut [f32; 16]) {
        let mut h = 1usize;
        while h < 16 {
            let mut i = 0usize;
            while i < 16 {
                for j in i..i + h {
                    let x = block[j];
                    let y = block[j + h];
                    block[j] = x + y;
                    block[j + h] = x - y;
                }
                i += h * 2;
            }
            h *= 2;
        }
        let norm = 0.25f32;
        for v in block.iter_mut() {
            *v *= norm;
        }
    }

    pub fn exl3_dequant_fwht16(&self, trellis_states: &[u16], scales: &[f32]) -> Vec<f32> {
        let n_blocks = trellis_states.len() / 16;
        #[cfg(unix)]
        if n_blocks > 0 && scales.len() >= n_blocks {
            if let Some(ops) = load_native_ops() {
                let mut out = vec![0.0f32; n_blocks * 16];
                let rc = unsafe {
                    (ops.exl3_dequant_dev)(
                        self.dev_id,
                        trellis_states.as_ptr(),
                        scales.as_ptr(),
                        out.as_mut_ptr(),
                        n_blocks as i32,
                    )
                };
                if rc == 0 {
                    return out;
                }
            }
        }
        let mut out = vec![0.0f32; n_blocks * 16];
        for b in 0..n_blocks {
            let mut blk = [0.0f32; 16];
            for i in 0..16 {
                let st = trellis_states[b * 16 + i] as u32;
                let h = st.wrapping_mul(0x9E37_79B9) ^ (st >> 7);
                let signed = ((h & 0xFFFF) as i16) as f32 / 32768.0;
                blk[i] = signed;
            }
            Self::fwht16_inplace(&mut blk);
            let sc = scales.get(b).copied().unwrap_or(1.0);
            for i in 0..16 {
                out[b * 16 + i] = bf16_to_f32(f32_to_bf16(blk[i] * sc));
            }
        }
        out
    }
}

pub struct DualBlackholeMesh {
    pub chip0: BlackholeEngine,
    pub chip1: BlackholeEngine,
}

pub type P300x2DualMesh = DualBlackholeMesh;

impl DualBlackholeMesh {
    pub fn new() -> Self {
        Self {
            chip0: BlackholeEngine::on_device(BlackholeBoard::P300x2, 0),
            chip1: BlackholeEngine::on_device(BlackholeBoard::P300x2, 1),
        }
    }

    pub fn p150a_pair() -> Self {
        Self {
            chip0: BlackholeEngine::on_device(BlackholeBoard::P150a, 0),
            chip1: BlackholeEngine::on_device(BlackholeBoard::P150a, 1),
        }
    }

    pub fn from_devices(board: BlackholeBoard, dev0: i32, dev1: i32) -> Self {
        Self {
            chip0: BlackholeEngine::on_device(board, dev0),
            chip1: BlackholeEngine::on_device(board, dev1),
        }
    }

    pub fn combined_gddr6_bytes(&self) -> u64 {
        self.chip0.spec.gddr6_bytes_per_asic + self.chip1.spec.gddr6_bytes_per_asic
    }

    pub fn combined_tensix_cores(&self) -> usize {
        self.chip0.spec.tensix_cores_per_asic + self.chip1.spec.tensix_cores_per_asic
    }

    pub fn combined_sram_bytes(&self) -> u64 {
        (self.chip0.spec.tensix_cores_per_asic as u64) * self.chip0.spec.sram_bytes_per_core
            + (self.chip1.spec.tensix_cores_per_asic as u64) * self.chip1.spec.sram_bytes_per_core
    }

    pub fn shard_weight_columns_bfp8(w_full: &[f32], k: usize, n: usize) -> (Vec<u8>, Vec<u8>) {
        assert!(n % 2 == 0, "TP=2 column sharding requires even N");
        let n_half = n / 2;
        let mut w0 = vec![0.0f32; k * n_half];
        let mut w1 = vec![0.0f32; k * n_half];
        for r in 0..k {
            w0[r * n_half..(r + 1) * n_half].copy_from_slice(&w_full[r * n..r * n + n_half]);
            w1[r * n_half..(r + 1) * n_half].copy_from_slice(&w_full[r * n + n_half..(r + 1) * n]);
        }
        (
            encode_bfp8_tiles(&w0, k, n_half),
            encode_bfp8_tiles(&w1, k, n_half),
        )
    }

    pub fn shard_weight_rows_bfp8(w_full: &[f32], k: usize, n: usize) -> (Vec<u8>, Vec<u8>) {
        assert!(k % 2 == 0, "TP=2 row sharding requires even K");
        let k_half = k / 2;
        let w0 = &w_full[0..k_half * n];
        let w1 = &w_full[k_half * n..k * n];
        (
            encode_bfp8_tiles(w0, k_half, n),
            encode_bfp8_tiles(w1, k_half, n),
        )
    }

    pub fn shard_weight_columns_bfp4(w_full: &[f32], k: usize, n: usize) -> (Vec<u8>, Vec<u8>) {
        assert!(n % 2 == 0, "TP=2 column sharding requires even N");
        let n_half = n / 2;
        let mut w0 = vec![0.0f32; k * n_half];
        let mut w1 = vec![0.0f32; k * n_half];
        for r in 0..k {
            w0[r * n_half..(r + 1) * n_half].copy_from_slice(&w_full[r * n..r * n + n_half]);
            w1[r * n_half..(r + 1) * n_half].copy_from_slice(&w_full[r * n + n_half..(r + 1) * n]);
        }
        (
            encode_bfp4_tiles(&w0, k, n_half),
            encode_bfp4_tiles(&w1, k, n_half),
        )
    }

    pub fn ring_allreduce_sum_devs(dev0: i32, dev1: i32, buf0: &mut [f32], buf1: &mut [f32]) {
        assert_eq!(buf0.len(), buf1.len());
        #[cfg(unix)]
        if !buf0.is_empty() {
            if let Some(ops) = load_native_ops() {
                let rc = unsafe {
                    (ops.allreduce_f32_dev)(dev0, dev1, buf0.as_mut_ptr(), buf1.as_mut_ptr(), buf0.len() as i32)
                };
                if rc == 0 {
                    return;
                }
            }
        }
        let _ = (dev0, dev1);
        for i in 0..buf0.len() {
            let s = buf0[i] + buf1[i];
            buf0[i] = s;
            buf1[i] = s;
        }
    }

    pub fn ring_allreduce_sum(buf0: &mut [f32], buf1: &mut [f32]) {
        Self::ring_allreduce_sum_devs(0, 1, buf0, buf1);
    }

    pub fn reduce_scatter_sum_devs(dev0: i32, dev1: i32, in0: &[f32], in1: &[f32]) -> (Vec<f32>, Vec<f32>) {
        assert_eq!(in0.len(), in1.len());
        assert_eq!(in0.len() % 2, 0);
        let half = in0.len() / 2;
        let mut out0 = vec![0.0f32; half];
        let mut out1 = vec![0.0f32; half];
        #[cfg(unix)]
        if !in0.is_empty() {
            if let Some(ops) = load_native_ops() {
                if let Some(f) = ops.reduce_scatter_f32_dev {
                    let rc = unsafe {
                        f(dev0, dev1, in0.as_ptr(), in1.as_ptr(), out0.as_mut_ptr(), out1.as_mut_ptr(), in0.len() as i32)
                    };
                    if rc == 0 {
                        return (out0, out1);
                    }
                }
            }
        }
        let _ = (dev0, dev1);
        for i in 0..half {
            out0[i] = in0[i] + in1[i];
            out1[i] = in0[half + i] + in1[half + i];
        }
        (out0, out1)
    }

    pub fn all_gather_devs(dev0: i32, dev1: i32, shard0: &[f32], shard1: &[f32]) -> (Vec<f32>, Vec<f32>) {
        assert_eq!(shard0.len(), shard1.len());
        let n = shard0.len();
        let mut out0 = vec![0.0f32; n * 2];
        let mut out1 = vec![0.0f32; n * 2];
        #[cfg(unix)]
        if !shard0.is_empty() {
            if let Some(ops) = load_native_ops() {
                if let Some(f) = ops.allgather_f32_dev {
                    let rc = unsafe {
                        f(dev0, dev1, shard0.as_ptr(), shard1.as_ptr(), out0.as_mut_ptr(), out1.as_mut_ptr(), n as i32)
                    };
                    if rc == 0 {
                        return (out0, out1);
                    }
                }
            }
        }
        let _ = (dev0, dev1);
        out0[..n].copy_from_slice(shard0);
        out0[n..].copy_from_slice(shard1);
        out1.copy_from_slice(&out0);
        (out0, out1)
    }

    pub fn broadcast_devs(dev0: i32, dev1: i32, src0: &[f32]) -> Vec<f32> {
        let mut dst1 = vec![0.0f32; src0.len()];
        #[cfg(unix)]
        if !src0.is_empty() {
            if let Some(ops) = load_native_ops() {
                if let Some(f) = ops.broadcast_f32_dev {
                    let rc = unsafe { f(dev0, dev1, src0.as_ptr(), dst1.as_mut_ptr(), src0.len() as i32) };
                    if rc == 0 {
                        return dst1;
                    }
                }
            }
        }
        let _ = (dev0, dev1);
        dst1.copy_from_slice(src0);
        dst1
    }

    pub fn dstreamer_draft_sync_devs(
        dev0: i32,
        dev1: i32,
        logits_chip0: &mut [f32],
        logits_chip1: &mut [f32],
        n_spec: usize,
        vocab_or_cand: usize,
    ) -> (Vec<i32>, Vec<i32>) {
        assert_eq!(logits_chip0.len(), n_spec * vocab_or_cand);
        assert_eq!(logits_chip1.len(), n_spec * vocab_or_cand);
        let mut toks0 = vec![0i32; n_spec];
        let mut toks1 = vec![0i32; n_spec];
        #[cfg(unix)]
        if n_spec > 0 && vocab_or_cand > 0 {
            if let Some(ops) = load_native_ops() {
                if let Some(f) = ops.dstreamer_draft_sync_dev {
                    let rc = unsafe {
                        f(
                            dev0,
                            dev1,
                            logits_chip0.as_mut_ptr(),
                            logits_chip1.as_mut_ptr(),
                            toks0.as_mut_ptr(),
                            toks1.as_mut_ptr(),
                            n_spec as i32,
                            vocab_or_cand as i32,
                        )
                    };
                    if rc == 0 {
                        return (toks0, toks1);
                    }
                }
            }
        }
        Self::ring_allreduce_sum_devs(dev0, dev1, logits_chip0, logits_chip1);
        for s in 0..n_spec {
            let row = &logits_chip0[s * vocab_or_cand..(s + 1) * vocab_or_cand];
            let mut best_idx = 0usize;
            let mut best_val = row[0];
            for (v, &val) in row.iter().enumerate().skip(1) {
                if val > best_val {
                    best_val = val;
                    best_idx = v;
                }
            }
            toks0[s] = best_idx as i32;
            toks1[s] = best_idx as i32;
        }
        (toks0, toks1)
    }

    pub fn tp2_column_parallel_linear(
        &self,
        x_full: &[f32],
        w0_bfp8: &[u8],
        w1_bfp8: &[u8],
        m: usize,
        k: usize,
        n: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let n_half = n / 2;
        std::thread::scope(|sc| {
            let h0 = sc.spawn(|| self.chip0.matmul_bfp8_tiled(x_full, w0_bfp8, m, k, n_half, false));
            let h1 = sc.spawn(|| self.chip1.matmul_bfp8_tiled(x_full, w1_bfp8, m, k, n_half, false));
            (h0.join().unwrap(), h1.join().unwrap())
        })
    }

    pub fn tp2_row_parallel_linear(
        &self,
        x_full: &[f32],
        w0_bfp8: &[u8],
        w1_bfp8: &[u8],
        m: usize,
        k: usize,
        n: usize,
    ) -> Vec<f32> {
        let k_half = k / 2;
        let mut x0 = vec![0.0f32; m * k_half];
        let mut x1 = vec![0.0f32; m * k_half];
        for r in 0..m {
            x0[r * k_half..(r + 1) * k_half].copy_from_slice(&x_full[r * k..r * k + k_half]);
            x1[r * k_half..(r + 1) * k_half].copy_from_slice(&x_full[r * k + k_half..(r + 1) * k]);
        }
        let (mut y0, mut y1) = std::thread::scope(|sc| {
            let h0 = sc.spawn(|| self.chip0.matmul_bfp8_tiled(&x0, w0_bfp8, m, k_half, n, false));
            let h1 = sc.spawn(|| self.chip1.matmul_bfp8_tiled(&x1, w1_bfp8, m, k_half, n, false));
            (h0.join().unwrap(), h1.join().unwrap())
        });
        Self::ring_allreduce_sum_devs(self.chip0.dev_id, self.chip1.dev_id, &mut y0, &mut y1);
        y0
    }

    pub fn tp2_swiglu_mlp(
        &self,
        x: &[f32],
        w_gate0: &[u8],
        w_gate1: &[u8],
        w_up0: &[u8],
        w_up1: &[u8],
        w_down0: &[u8],
        w_down1: &[u8],
        m: usize,
        d_model: usize,
        d_ff: usize,
    ) -> Vec<f32> {
        let ff_half = d_ff / 2;
        let (mut y0, mut y1) = std::thread::scope(|sc| {
            let h0 = sc.spawn(|| {
                let g0 = self.chip0.matmul_bfp8_tiled(x, w_gate0, m, d_model, ff_half, false);
                let u0 = self.chip0.matmul_bfp8_tiled(x, w_up0, m, d_model, ff_half, false);
                let a0 = self.chip0.swiglu_tiled(&g0, &u0);
                self.chip0.matmul_bfp8_tiled(&a0, w_down0, m, ff_half, d_model, false)
            });
            let h1 = sc.spawn(|| {
                let g1 = self.chip1.matmul_bfp8_tiled(x, w_gate1, m, d_model, ff_half, false);
                let u1 = self.chip1.matmul_bfp8_tiled(x, w_up1, m, d_model, ff_half, false);
                let a1 = self.chip1.swiglu_tiled(&g1, &u1);
                self.chip1.matmul_bfp8_tiled(&a1, w_down1, m, ff_half, d_model, false)
            });
            (h0.join().unwrap(), h1.join().unwrap())
        });
        Self::ring_allreduce_sum_devs(self.chip0.dev_id, self.chip1.dev_id, &mut y0, &mut y1);
        y0
    }

    pub fn tp2_dstreamer_l1_draft_step(
        &self,
        x_slot: &[f32],
        w_head0_bfp8: &[u8],
        w_head1_bfp8: &[u8],
        n_spec: usize,
        hidden_dim: usize,
        vocab_or_cand: usize,
    ) -> (Vec<i32>, Vec<i32>) {
        let k_half = hidden_dim / 2;
        let mut x0 = vec![0.0f32; n_spec * k_half];
        let mut x1 = vec![0.0f32; n_spec * k_half];
        for r in 0..n_spec {
            x0[r * k_half..(r + 1) * k_half].copy_from_slice(&x_slot[r * hidden_dim..r * hidden_dim + k_half]);
            x1[r * k_half..(r + 1) * k_half].copy_from_slice(&x_slot[r * hidden_dim + k_half..(r + 1) * hidden_dim]);
        }
        let (mut l0, mut l1) = std::thread::scope(|sc| {
            let h0 = sc.spawn(|| {
                self.chip0.l1_sharded_matmul(&x0, w_head0_bfp8, n_spec, k_half, vocab_or_cand, false, L1WeightFormat::Bfp8)
            });
            let h1 = sc.spawn(|| {
                self.chip1.l1_sharded_matmul(&x1, w_head1_bfp8, n_spec, k_half, vocab_or_cand, false, L1WeightFormat::Bfp8)
            });
            (h0.join().unwrap(), h1.join().unwrap())
        });
        Self::dstreamer_draft_sync_devs(
            self.chip0.dev_id,
            self.chip1.dev_id,
            &mut l0,
            &mut l1,
            n_spec,
            vocab_or_cand,
        )
    }
}

impl Default for DualBlackholeMesh {
    fn default() -> Self {
        Self::new()
    }
}
