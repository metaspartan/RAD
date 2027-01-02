use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
#[cfg(unix)]
use std::sync::OnceLock;

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MuseDenseSlot {
    LmHead = 0,
    AttnQ = 10,
    AttnGate = 11,
    AttnK = 12,
    AttnV = 13,
    AttnO = 14,
    FfnGate = 20,
    FfnUp = 21,
    FfnDown = 22,
    DsFc = 60,
    DsQ = 61,
    DsK = 62,
    DsV = 63,
    DsO = 64,
    DsGate = 65,
    DsUp = 66,
    DsDown = 67,
    DsConvProj = 68,
    DsSelProj = 69,
    DsFfnConvProj = 70,
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MuseVecSlot {
    OutNorm = 0,
    AttnNorm = 10,
    PostAttnNorm = 11,
    FfnNorm = 12,
    PostFfnNorm = 13,
    QNorm = 14,
    KNorm = 15,
    DsInNorm = 60,
    DsPostNorm = 61,
    DsQNorm = 62,
    DsKNorm = 63,
    DsBaseKern = 64,
    DsHidNorm = 65,
    DsOutNorm = 66,
    DsFfnBaseKern = 67,
}

#[cfg(unix)]
extern "C" {
    fn dlsym(handle: *mut std::ffi::c_void, symbol: *const std::ffi::c_char) -> *mut std::ffi::c_void;
}

#[cfg(unix)]
struct NativeMuseOps {
    create: unsafe extern "C" fn(
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        f32,
        f32,
        f32,
        f32,
        f32,
        f32,
        *const u8,
        *const u8,
    ) -> i64,
    destroy: unsafe extern "C" fn(i64) -> i32,
    upload_tok_embd: unsafe extern "C" fn(i64, *const u16, i32, i32) -> i32,
    upload_dense: unsafe extern "C" fn(i64, i32, i32, *const f32, *const u16, i32, i32, i32, i32) -> i32,
    upload_vec: unsafe extern "C" fn(i64, i32, i32, *const f32, i32) -> i32,
    upload_ds_selector: unsafe extern "C" fn(i64, *const u16, *const u16, i32, i32, f32) -> i32,
    upload_ds_lm_head: Option<unsafe extern "C" fn(i64, *const u16, *const i32, i32, i32, i32) -> i32>,
    finalize: unsafe extern "C" fn(i64, i32, i32, *const i32, i32, i32, i32, i32) -> i32,
    set_ds_causal: Option<unsafe extern "C" fn(i64, i32) -> i32>,
    set_kv_tq_bits: Option<unsafe extern "C" fn(i64, i32) -> i32>,
    reset_seq: unsafe extern "C" fn(i64, i32) -> i32,
    prefill: unsafe extern "C" fn(i64, i32, *const i32, i32, i32, *mut i32) -> i32,
    step_decode: unsafe extern "C" fn(i64, i32, i32, i32, *mut i32) -> i32,
    step_decode_batch: Option<unsafe extern "C" fn(i64, *const i32, *const i32, *const i32, i32, *mut i32) -> i32>,
    step_decode_batch_pair: Option<
        unsafe extern "C" fn(
            i64,
            *const i32,
            *const i32,
            *const i32,
            *const i32,
            i32,
            i32,
            *mut i32,
            *mut i32,
            *mut i32,
        ) -> i32,
    >,
    commit_batch_pair: Option<unsafe extern "C" fn(i64, *const i32, *const i32, i32) -> i32>,
    commit_batch_spec: Option<unsafe extern "C" fn(i64, *const i32, *const i32, i32) -> i32>,
    step_decode_batch_spec: Option<
        unsafe extern "C" fn(i64, *const i32, *const i32, *const i32, *const i32, i32, *mut i32) -> i32,
    >,
    verify_tree: unsafe extern "C" fn(i64, i32, *const i32, *const i32, *const i32, *const u64, i32, i32, *mut i32) -> i32,
    commit_tree: unsafe extern "C" fn(i64, i32, *const i32, i32, i32) -> i32,
    dstreamer_draft: unsafe extern "C" fn(i64, i32, i32, i32, i32, *mut i32) -> i32,
    dstreamer_draft_tree: Option<
        unsafe extern "C" fn(i64, i32, i32, i32, i32, i32, *mut i32, *mut i32, *mut i32, *mut u64) -> i32,
    >,
    commit_and_draft_tree: Option<
        unsafe extern "C" fn(
            i64,
            i32,
            *const i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            *mut i32,
            *mut i32,
            *mut i32,
            *mut u64,
        ) -> i32,
    >,
    dstreamer_draft_multi: Option<unsafe extern "C" fn(i64, *const i32, *const i32, *const i32, i32, *mut i32) -> i32>,
    dstreamer_draft_multi_k: Option<
        unsafe extern "C" fn(i64, *const i32, *const i32, *const i32, *const i32, i32, *mut i32) -> i32,
    >,
}

#[cfg(unix)]
unsafe impl Send for NativeMuseOps {}
#[cfg(unix)]
unsafe impl Sync for NativeMuseOps {}

#[cfg(unix)]
static MUSE_OPS: OnceLock<Option<NativeMuseOps>> = OnceLock::new();

#[cfg(unix)]
fn load_muse_ops() -> Option<&'static NativeMuseOps> {
    MUSE_OPS
        .get_or_init(|| {
            let handle = crate::ops::open_native_tt_lib()?;
            let sym = |name: &[u8]| -> Option<*mut std::ffi::c_void> {
                let cs = std::ffi::CStr::from_bytes_with_nul(name).ok()?;
                let ptr = unsafe { dlsym(handle, cs.as_ptr()) };
                if ptr.is_null() { None } else { Some(ptr) }
            };
            unsafe {
                Some(NativeMuseOps {
                    create: std::mem::transmute(sym(b"rad_tt_muse_create\0")?),
                    destroy: std::mem::transmute(sym(b"rad_tt_muse_destroy\0")?),
                    upload_tok_embd: std::mem::transmute(sym(b"rad_tt_muse_upload_tok_embd\0")?),
                    upload_dense: std::mem::transmute(sym(b"rad_tt_muse_upload_dense\0")?),
                    upload_vec: std::mem::transmute(sym(b"rad_tt_muse_upload_vec\0")?),
                    upload_ds_selector: std::mem::transmute(sym(b"rad_tt_muse_upload_ds_selector\0")?),
                    upload_ds_lm_head: sym(b"rad_tt_muse_upload_ds_lm_head\0").map(|p| std::mem::transmute(p)),
                    finalize: std::mem::transmute(sym(b"rad_tt_muse_finalize\0")?),
                    set_ds_causal: sym(b"rad_tt_muse_set_ds_causal\0").map(|p| std::mem::transmute(p)),
                    set_kv_tq_bits: sym(b"rad_tt_muse_set_kv_tq_bits\0").map(|p| std::mem::transmute(p)),
                    reset_seq: std::mem::transmute(sym(b"rad_tt_muse_reset_seq\0")?),
                    prefill: std::mem::transmute(sym(b"rad_tt_muse_prefill\0")?),
                    step_decode: std::mem::transmute(sym(b"rad_tt_muse_step_decode\0")?),
                    step_decode_batch: sym(b"rad_tt_muse_step_decode_batch\0").map(|p| std::mem::transmute(p)),
                    step_decode_batch_pair: sym(b"rad_tt_muse_step_decode_batch_pair\0").map(|p| std::mem::transmute(p)),
                    commit_batch_pair: sym(b"rad_tt_muse_commit_batch_pair\0").map(|p| std::mem::transmute(p)),
                    commit_batch_spec: sym(b"rad_tt_muse_commit_batch_spec\0").map(|p| std::mem::transmute(p)),
                    step_decode_batch_spec: sym(b"rad_tt_muse_step_decode_batch_spec\0").map(|p| std::mem::transmute(p)),
                    verify_tree: std::mem::transmute(sym(b"rad_tt_muse_verify_tree\0")?),
                    commit_tree: std::mem::transmute(sym(b"rad_tt_muse_commit_tree\0")?),
                    dstreamer_draft: std::mem::transmute(sym(b"rad_tt_muse_dstreamer_draft\0")?),
                    dstreamer_draft_tree: sym(b"rad_tt_muse_dstreamer_draft_tree\0").map(|p| std::mem::transmute(p)),
                    commit_and_draft_tree: sym(b"rad_tt_muse_commit_and_draft_tree\0").map(|p| std::mem::transmute(p)),
                    dstreamer_draft_multi: sym(b"rad_tt_muse_dstreamer_draft_multi\0").map(|p| std::mem::transmute(p)),
                    dstreamer_draft_multi_k: sym(b"rad_tt_muse_dstreamer_draft_multi_k\0").map(|p| std::mem::transmute(p)),
                })
            }
        })
        .as_ref()
}

pub struct TtMuseEngine {
    #[cfg_attr(not(unix), allow(dead_code))]
    handle: i64,
    #[cfg_attr(not(unix), allow(dead_code))]
    lock: Mutex<()>,
    finalized: AtomicBool,
    has_dstreamer: AtomicBool,
    ds_k: AtomicUsize,
}

unsafe impl Send for TtMuseEngine {}
unsafe impl Sync for TtMuseEngine {}

impl TtMuseEngine {
    pub fn available() -> bool {
        #[cfg(unix)]
        {
            load_muse_ops().is_some()
        }
        #[cfg(not(unix))]
        {
            false
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_create(
        dev_id: i32,
        n_layers: i32,
        n_embd: i32,
        n_ff: i32,
        n_head: i32,
        n_head_kv: i32,
        head_dim: i32,
        vocab_size: i32,
        max_ctx: i32,
        swa_window: i32,
        rope_theta: f32,
        rms_eps: f32,
        post_norm_eps: f32,
        qk_scale_factor: f32,
        output_multiplier: f32,
        final_logit_softcap: f32,
        layer_is_swa: &[u8],
        layer_no_rope: &[u8],
    ) -> Option<Self> {
        #[cfg(unix)]
        {
            let ops = load_muse_ops()?;
            let swa_ptr = if layer_is_swa.len() >= n_layers as usize {
                layer_is_swa.as_ptr()
            } else {
                std::ptr::null()
            };
            let nr_ptr = if layer_no_rope.len() >= n_layers as usize {
                layer_no_rope.as_ptr()
            } else {
                std::ptr::null()
            };
            let handle = unsafe {
                (ops.create)(
                    dev_id,
                    n_layers,
                    n_embd,
                    n_ff,
                    n_head,
                    n_head_kv,
                    head_dim,
                    vocab_size,
                    max_ctx,
                    swa_window,
                    rope_theta,
                    rms_eps,
                    post_norm_eps,
                    qk_scale_factor,
                    output_multiplier,
                    final_logit_softcap,
                    swa_ptr,
                    nr_ptr,
                )
            };
            if handle <= 0 {
                return None;
            }
            Some(Self {
                handle,
                lock: Mutex::new(()),
                finalized: AtomicBool::new(false),
                has_dstreamer: AtomicBool::new(false),
                ds_k: AtomicUsize::new(0),
            })
        }
        #[cfg(not(unix))]
        {
            let _ = (
                dev_id,
                n_layers,
                n_embd,
                n_ff,
                n_head,
                n_head_kv,
                head_dim,
                vocab_size,
                max_ctx,
                swa_window,
                rope_theta,
                rms_eps,
                post_norm_eps,
                qk_scale_factor,
                output_multiplier,
                final_logit_softcap,
                layer_is_swa,
                layer_no_rope,
            );
            None
        }
    }

    pub fn is_finalized(&self) -> bool {
        self.finalized.load(Ordering::Acquire)
    }

    pub fn has_dstreamer(&self) -> bool {
        self.has_dstreamer.load(Ordering::Acquire)
    }

    pub fn ds_k(&self) -> usize {
        self.ds_k.load(Ordering::Acquire)
    }

    pub fn supports_batch_spec(&self) -> bool {
        #[cfg(unix)]
        {
            load_muse_ops().map(|o| o.step_decode_batch_spec.is_some()).unwrap_or(false)
        }
        #[cfg(not(unix))]
        {
            false
        }
    }

    pub fn supports_dstreamer_draft_multi(&self) -> bool {
        #[cfg(unix)]
        {
            self.has_dstreamer() && load_muse_ops().map(|o| o.dstreamer_draft_multi.is_some()).unwrap_or(false)
        }
        #[cfg(not(unix))]
        {
            false
        }
    }

    pub fn supports_dstreamer_draft_multi_k(&self) -> bool {
        #[cfg(unix)]
        {
            self.has_dstreamer() && load_muse_ops().map(|o| o.dstreamer_draft_multi_k.is_some()).unwrap_or(false)
        }
        #[cfg(not(unix))]
        {
            false
        }
    }

    pub fn supports_commit_and_draft_tree(&self) -> bool {
        #[cfg(unix)]
        {
            self.has_dstreamer() && load_muse_ops().map(|o| o.commit_and_draft_tree.is_some()).unwrap_or(false)
        }
        #[cfg(not(unix))]
        {
            false
        }
    }

    pub fn upload_tok_embd(&self, bf16_rows: &[u16], vocab: usize, n_embd: usize) -> Result<(), String> {
        #[cfg(unix)]
        {
            let _g = self.lock.lock().map_err(|_| "tt_muse lock poisoned".to_string())?;
            let ops = load_muse_ops().ok_or_else(|| "rad_tt_muse ops unavailable".to_string())?;
            let rc = unsafe { (ops.upload_tok_embd)(self.handle, bf16_rows.as_ptr(), vocab as i32, n_embd as i32) };
            if rc != 0 {
                return Err(format!("rad_tt_muse_upload_tok_embd failed rc={rc}"));
            }
            Ok(())
        }
        #[cfg(not(unix))]
        {
            let _ = (bf16_rows, vocab, n_embd);
            Err("rad_tt_muse unsupported on this platform".to_string())
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upload_dense(
        &self,
        layer_idx: i32,
        slot: MuseDenseSlot,
        w_f32: Option<&[f32]>,
        w_bf16: Option<&[u16]>,
        n_out: usize,
        n_in: usize,
        fmt_bfp8: bool,
        in_l1: bool,
    ) -> Result<(), String> {
        #[cfg(unix)]
        {
            let _g = self.lock.lock().map_err(|_| "tt_muse lock poisoned".to_string())?;
            let ops = load_muse_ops().ok_or_else(|| "rad_tt_muse ops unavailable".to_string())?;
            let pf = w_f32.map_or(std::ptr::null(), |s| s.as_ptr());
            let pb = w_bf16.map_or(std::ptr::null(), |s| s.as_ptr());
            let rc = unsafe {
                (ops.upload_dense)(
                    self.handle,
                    layer_idx,
                    slot as i32,
                    pf,
                    pb,
                    n_out as i32,
                    n_in as i32,
                    if fmt_bfp8 { 1 } else { 0 },
                    if in_l1 { 1 } else { 0 },
                )
            };
            if rc != 0 {
                return Err(format!(
                    "rad_tt_muse_upload_dense failed rc={rc} layer={layer_idx} slot={slot:?} shape=({n_out},{n_in})"
                ));
            }
            Ok(())
        }
        #[cfg(not(unix))]
        {
            let _ = (layer_idx, slot, w_f32, w_bf16, n_out, n_in, fmt_bfp8, in_l1);
            Err("rad_tt_muse unsupported on this platform".to_string())
        }
    }

    pub fn upload_dense_f32(
        &self,
        layer_idx: i32,
        slot: MuseDenseSlot,
        w_f32: &[f32],
        n_out: usize,
        n_in: usize,
        fmt_bfp8: bool,
        in_l1: bool,
    ) -> Result<(), String> {
        self.upload_dense(layer_idx, slot, Some(w_f32), None, n_out, n_in, fmt_bfp8, in_l1)
    }

    pub fn upload_dense_bf16(
        &self,
        layer_idx: i32,
        slot: MuseDenseSlot,
        w_bf16: &[u16],
        n_out: usize,
        n_in: usize,
        fmt_bfp8: bool,
        in_l1: bool,
    ) -> Result<(), String> {
        self.upload_dense(layer_idx, slot, None, Some(w_bf16), n_out, n_in, fmt_bfp8, in_l1)
    }

    pub fn upload_vec(&self, layer_idx: i32, vec_slot: MuseVecSlot, data: &[f32]) -> Result<(), String> {
        #[cfg(unix)]
        {
            let _g = self.lock.lock().map_err(|_| "tt_muse lock poisoned".to_string())?;
            let ops = load_muse_ops().ok_or_else(|| "rad_tt_muse ops unavailable".to_string())?;
            let rc = unsafe {
                (ops.upload_vec)(self.handle, layer_idx, vec_slot as i32, data.as_ptr(), data.len() as i32)
            };
            if rc != 0 {
                return Err(format!(
                    "rad_tt_muse_upload_vec failed rc={rc} layer={layer_idx} slot={vec_slot:?} len={}",
                    data.len()
                ));
            }
            Ok(())
        }
        #[cfg(not(unix))]
        {
            let _ = (layer_idx, vec_slot, data);
            Err("rad_tt_muse unsupported on this platform".to_string())
        }
    }

    pub fn upload_ds_selector(
        &self,
        pred_cb_bf16: &[u16],
        succ_cb_bf16: &[u16],
        vocab: usize,
        rank: usize,
        softcap: f32,
    ) -> Result<(), String> {
        #[cfg(unix)]
        {
            let _g = self.lock.lock().map_err(|_| "tt_muse lock poisoned".to_string())?;
            let ops = load_muse_ops().ok_or_else(|| "rad_tt_muse ops unavailable".to_string())?;
            let rc = unsafe {
                (ops.upload_ds_selector)(
                    self.handle,
                    pred_cb_bf16.as_ptr(),
                    succ_cb_bf16.as_ptr(),
                    vocab as i32,
                    rank as i32,
                    softcap,
                )
            };
            if rc != 0 {
                return Err(format!("rad_tt_muse_upload_ds_selector failed rc={rc}"));
            }
            Ok(())
        }
        #[cfg(not(unix))]
        {
            let _ = (pred_cb_bf16, succ_cb_bf16, vocab, rank, softcap);
            Err("rad_tt_muse unsupported on this platform".to_string())
        }
    }

    pub fn upload_ds_lm_head(
        &self,
        w_bf16: &[u16],
        id_map: &[i32],
        n_sub: usize,
        n_in: usize,
        fmt_bfp8: bool,
    ) -> Result<(), String> {
        #[cfg(unix)]
        {
            let _g = self.lock.lock().map_err(|_| "tt_muse lock poisoned".to_string())?;
            let ops = load_muse_ops().ok_or_else(|| "rad_tt_muse ops unavailable".to_string())?;
            let Some(f) = ops.upload_ds_lm_head else {
                return Ok(());
            };
            let rc = unsafe {
                f(
                    self.handle,
                    w_bf16.as_ptr(),
                    id_map.as_ptr(),
                    n_sub as i32,
                    n_in as i32,
                    if fmt_bfp8 { 1 } else { 0 },
                )
            };
            if rc != 0 {
                return Err(format!("rad_tt_muse_upload_ds_lm_head failed rc={rc}"));
            }
            Ok(())
        }
        #[cfg(not(unix))]
        {
            let _ = (w_bf16, id_map, n_sub, n_in, fmt_bfp8);
            Err("rad_tt_muse unsupported on this platform".to_string())
        }
    }

    pub fn finalize(
        &self,
        has_dstreamer: bool,
        ds_n_layers: usize,
        tap_layers: &[i32],
        ds_k: usize,
        ds_group_size: usize,
        ds_mask_id: i32,
    ) -> Result<(), String> {
        #[cfg(unix)]
        {
            let _g = self.lock.lock().map_err(|_| "tt_muse lock poisoned".to_string())?;
            let ops = load_muse_ops().ok_or_else(|| "rad_tt_muse ops unavailable".to_string())?;
            let tp = if tap_layers.is_empty() { std::ptr::null() } else { tap_layers.as_ptr() };
            let rc = unsafe {
                (ops.finalize)(
                    self.handle,
                    if has_dstreamer { 1 } else { 0 },
                    ds_n_layers as i32,
                    tp,
                    tap_layers.len() as i32,
                    ds_k as i32,
                    ds_group_size as i32,
                    ds_mask_id,
                )
            };
            if rc != 0 {
                return Err(format!("rad_tt_muse_finalize failed rc={rc}"));
            }
            self.has_dstreamer.store(has_dstreamer, Ordering::Release);
            self.ds_k.store(ds_k, Ordering::Release);
            self.finalized.store(true, Ordering::Release);
            Ok(())
        }
        #[cfg(not(unix))]
        {
            let _ = (has_dstreamer, ds_n_layers, tap_layers, ds_k, ds_group_size, ds_mask_id);
            Err("rad_tt_muse unsupported on this platform".to_string())
        }
    }

    pub fn set_ds_causal(&self, causal_block: bool) -> Result<(), String> {
        #[cfg(unix)]
        {
            let _g = self.lock.lock().map_err(|_| "tt_muse lock poisoned".to_string())?;
            let ops = load_muse_ops().ok_or_else(|| "rad_tt_muse ops unavailable".to_string())?;
            let Some(f) = ops.set_ds_causal else {
                return Ok(());
            };
            let rc = unsafe { f(self.handle, if causal_block { 1 } else { 0 }) };
            if rc != 0 {
                return Err(format!("rad_tt_muse_set_ds_causal failed rc={rc}"));
            }
            Ok(())
        }
        #[cfg(not(unix))]
        {
            let _ = causal_block;
            Err("rad_tt_muse unsupported on this platform".to_string())
        }
    }

    pub fn set_kv_tq_bits(&self, kv_tq_bits: i32) -> Result<(), String> {
        #[cfg(unix)]
        {
            let _g = self.lock.lock().map_err(|_| "tt_muse lock poisoned".to_string())?;
            let ops = load_muse_ops().ok_or_else(|| "rad_tt_muse ops unavailable".to_string())?;
            let Some(f) = ops.set_kv_tq_bits else {
                return Ok(());
            };
            let rc = unsafe { f(self.handle, kv_tq_bits) };
            if rc != 0 {
                return Err(format!("rad_tt_muse_set_kv_tq_bits failed rc={rc}"));
            }
            Ok(())
        }
        #[cfg(not(unix))]
        {
            let _ = kv_tq_bits;
            Err("rad_tt_muse unsupported on this platform".to_string())
        }
    }

    pub fn ensure_finalized(&self) -> Result<(), String> {
        if self.is_finalized() {
            return Ok(());
        }
        self.finalize(false, 0, &[], 0, 0, -1)
    }

    pub fn reset_seq(&self, seq_id: usize) -> Result<(), String> {
        #[cfg(unix)]
        {
            let _g = self.lock.lock().map_err(|_| "tt_muse lock poisoned".to_string())?;
            let ops = load_muse_ops().ok_or_else(|| "rad_tt_muse ops unavailable".to_string())?;
            let rc = unsafe { (ops.reset_seq)(self.handle, seq_id as i32) };
            if rc != 0 {
                return Err(format!("rad_tt_muse_reset_seq failed rc={rc} seq={seq_id}"));
            }
            Ok(())
        }
        #[cfg(not(unix))]
        {
            let _ = seq_id;
            Err("rad_tt_muse unsupported on this platform".to_string())
        }
    }

    pub fn prefill(&self, seq_id: usize, tok_ids: &[i32], pos0: usize) -> Result<i32, String> {
        #[cfg(unix)]
        {
            self.ensure_finalized()?;
            let _g = self.lock.lock().map_err(|_| "tt_muse lock poisoned".to_string())?;
            let ops = load_muse_ops().ok_or_else(|| "rad_tt_muse ops unavailable".to_string())?;
            let mut out_tok = 0i32;
            let rc = unsafe {
                (ops.prefill)(
                    self.handle,
                    seq_id as i32,
                    tok_ids.as_ptr(),
                    tok_ids.len() as i32,
                    pos0 as i32,
                    &mut out_tok,
                )
            };
            if rc != 0 {
                return Err(format!("rad_tt_muse_prefill failed rc={rc} seq={seq_id} n={} pos0={pos0}", tok_ids.len()));
            }
            Ok(out_tok)
        }
        #[cfg(not(unix))]
        {
            let _ = (seq_id, tok_ids, pos0);
            Err("rad_tt_muse unsupported on this platform".to_string())
        }
    }

    pub fn step_decode(&self, seq_id: usize, tok_id: i32, pos: usize) -> Result<i32, String> {
        #[cfg(unix)]
        {
            self.ensure_finalized()?;
            let _g = self.lock.lock().map_err(|_| "tt_muse lock poisoned".to_string())?;
            let ops = load_muse_ops().ok_or_else(|| "rad_tt_muse ops unavailable".to_string())?;
            let mut out_tok = 0i32;
            let rc = unsafe { (ops.step_decode)(self.handle, seq_id as i32, tok_id, pos as i32, &mut out_tok) };
            if rc != 0 {
                return Err(format!("rad_tt_muse_step_decode failed rc={rc} seq={seq_id} pos={pos}"));
            }
            Ok(out_tok)
        }
        #[cfg(not(unix))]
        {
            let _ = (seq_id, tok_id, pos);
            Err("rad_tt_muse unsupported on this platform".to_string())
        }
    }

    pub fn step_decode_batch(&self, seq_ids: &[i32], tok_ids: &[i32], poss: &[i32]) -> Result<Vec<i32>, String> {
        #[cfg(unix)]
        {
            self.ensure_finalized()?;
            let _g = self.lock.lock().map_err(|_| "tt_muse lock poisoned".to_string())?;
            let ops = load_muse_ops().ok_or_else(|| "rad_tt_muse ops unavailable".to_string())?;
            let b = seq_ids.len();
            if b == 0 || b != tok_ids.len() || b != poss.len() {
                return Err(format!("invalid step_decode_batch len b={b}"));
            }
            let Some(f) = ops.step_decode_batch else {
                let mut out = Vec::with_capacity(b);
                for i in 0..b {
                    let mut next = 0i32;
                    let rc = unsafe { (ops.step_decode)(self.handle, seq_ids[i], tok_ids[i], poss[i], &mut next) };
                    if rc != 0 {
                        return Err(format!("rad_tt_muse_step_decode fallback failed rc={rc} seq={}", seq_ids[i]));
                    }
                    out.push(next);
                }
                return Ok(out);
            };
            let mut out = vec![0i32; b];
            let rc = unsafe { f(self.handle, seq_ids.as_ptr(), tok_ids.as_ptr(), poss.as_ptr(), b as i32, out.as_mut_ptr()) };
            if rc != 0 {
                return Err(format!("rad_tt_muse_step_decode_batch failed rc={rc} b={b}"));
            }
            Ok(out)
        }
        #[cfg(not(unix))]
        {
            let _ = (seq_ids, tok_ids, poss);
            Err("rad_tt_muse unsupported on this platform".to_string())
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_decode_batch_pair(
        &self,
        seq_ids: &[i32],
        anchor_toks: &[i32],
        draft_toks: &[i32],
        pos0s: &[i32],
        auto_commit: bool,
    ) -> Result<(Vec<i32>, Vec<i32>, Vec<bool>), String> {
        let n = seq_ids.len();
        if n == 0 || n > 8 || anchor_toks.len() != n || draft_toks.len() != n || pos0s.len() != n {
            return Err(format!("invalid step_decode_batch_pair args n={n}"));
        }
        #[cfg(unix)]
        {
            self.ensure_finalized()?;
            let _g = self.lock.lock().map_err(|_| "tt_muse lock poisoned".to_string())?;
            let ops = load_muse_ops().ok_or_else(|| "rad_tt_muse ops unavailable".to_string())?;
            let Some(f) = ops.step_decode_batch_pair else {
                return Err("rad_tt_muse_step_decode_batch_pair unavailable".to_string());
            };
            let mut a_preds = vec![0i32; n];
            let mut d_preds = vec![0i32; n];
            let mut acc_i32 = vec![0i32; n];
            let rc = unsafe {
                f(
                    self.handle,
                    seq_ids.as_ptr(),
                    anchor_toks.as_ptr(),
                    draft_toks.as_ptr(),
                    pos0s.as_ptr(),
                    n as i32,
                    if auto_commit { 1 } else { 0 },
                    a_preds.as_mut_ptr(),
                    d_preds.as_mut_ptr(),
                    acc_i32.as_mut_ptr(),
                )
            };
            if rc != 0 {
                return Err(format!("rad_tt_muse_step_decode_batch_pair failed rc={rc} n={n}"));
            }
            Ok((a_preds, d_preds, acc_i32.into_iter().map(|v| v != 0).collect()))
        }
        #[cfg(not(unix))]
        {
            let _ = (seq_ids, anchor_toks, draft_toks, pos0s, auto_commit);
            Err("rad_tt_muse unsupported on this platform".to_string())
        }
    }

    pub fn commit_batch_pair(&self, seq_ids: &[i32], acc_lens: &[i32]) -> Result<(), String> {
        let n = seq_ids.len();
        if n == 0 || n > 8 || acc_lens.len() != n {
            return Err(format!("invalid commit_batch_pair args n={n}"));
        }
        #[cfg(unix)]
        {
            let _g = self.lock.lock().map_err(|_| "tt_muse lock poisoned".to_string())?;
            let ops = load_muse_ops().ok_or_else(|| "rad_tt_muse ops unavailable".to_string())?;
            let Some(f) = ops.commit_batch_pair else {
                return Ok(());
            };
            let rc = unsafe { f(self.handle, seq_ids.as_ptr(), acc_lens.as_ptr(), n as i32) };
            if rc != 0 {
                return Err(format!("rad_tt_muse_commit_batch_pair failed rc={rc} n={n}"));
            }
            Ok(())
        }
        #[cfg(not(unix))]
        {
            let _ = (seq_ids, acc_lens);
            Err("rad_tt_muse unsupported on this platform".to_string())
        }
    }

    pub fn commit_batch_spec(&self, seq_ids: &[i32], acc_lens: &[i32]) -> Result<(), String> {
        let n = seq_ids.len();
        if n == 0 || n > 8 || acc_lens.len() != n {
            return Err(format!("invalid commit_batch_spec args n={n}"));
        }
        #[cfg(unix)]
        {
            let _g = self.lock.lock().map_err(|_| "tt_muse lock poisoned".to_string())?;
            let ops = load_muse_ops().ok_or_else(|| "rad_tt_muse ops unavailable".to_string())?;
            let Some(f) = ops.commit_batch_spec else {
                return Ok(());
            };
            let rc = unsafe { f(self.handle, seq_ids.as_ptr(), acc_lens.as_ptr(), n as i32) };
            if rc != 0 {
                return Err(format!("rad_tt_muse_commit_batch_spec failed rc={rc} n={n}"));
            }
            Ok(())
        }
        #[cfg(not(unix))]
        {
            let _ = (seq_ids, acc_lens);
            Err("rad_tt_muse unsupported on this platform".to_string())
        }
    }

    pub fn step_decode_batch_spec(
        &self,
        seq_ids: &[i32],
        tok_ids: &[i32],
        pos0s: &[i32],
        n_toks_per_seq: &[i32],
    ) -> Result<Vec<i32>, String> {
        let n = seq_ids.len();
        if n == 0 || n > 8 || pos0s.len() != n || n_toks_per_seq.len() != n {
            return Err(format!("invalid step_decode_batch_spec args n={n}"));
        }
        let total: usize = n_toks_per_seq.iter().map(|&k| k.max(0) as usize).sum();
        if total == 0 || total > 32 || tok_ids.len() != total {
            return Err(format!("invalid step_decode_batch_spec total={total}"));
        }
        #[cfg(unix)]
        {
            self.ensure_finalized()?;
            let _g = self.lock.lock().map_err(|_| "tt_muse lock poisoned".to_string())?;
            let ops = load_muse_ops().ok_or_else(|| "rad_tt_muse ops unavailable".to_string())?;
            let Some(f) = ops.step_decode_batch_spec else {
                return Err("rad_tt_muse_step_decode_batch_spec unavailable".to_string());
            };
            let mut out = vec![0i32; total];
            let rc = unsafe {
                f(
                    self.handle,
                    seq_ids.as_ptr(),
                    tok_ids.as_ptr(),
                    pos0s.as_ptr(),
                    n_toks_per_seq.as_ptr(),
                    n as i32,
                    out.as_mut_ptr(),
                )
            };
            if rc != 0 {
                return Err(format!("rad_tt_muse_step_decode_batch_spec failed rc={rc} n={n} total={total}"));
            }
            Ok(out)
        }
        #[cfg(not(unix))]
        {
            let _ = (seq_ids, tok_ids, pos0s, n_toks_per_seq);
            Err("rad_tt_muse unsupported on this platform".to_string())
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn verify_tree(
        &self,
        seq_id: usize,
        tok_ids: &[i32],
        parents: &[i32],
        depths: &[i32],
        anc_masks: &[u64],
        pos0: usize,
    ) -> Result<Vec<i32>, String> {
        #[cfg(unix)]
        {
            self.ensure_finalized()?;
            let _g = self.lock.lock().map_err(|_| "tt_muse lock poisoned".to_string())?;
            let ops = load_muse_ops().ok_or_else(|| "rad_tt_muse ops unavailable".to_string())?;
            let b = tok_ids.len();
            let mut preds = vec![0i32; b];
            let rc = unsafe {
                (ops.verify_tree)(
                    self.handle,
                    seq_id as i32,
                    tok_ids.as_ptr(),
                    parents.as_ptr(),
                    depths.as_ptr(),
                    anc_masks.as_ptr(),
                    pos0 as i32,
                    b as i32,
                    preds.as_mut_ptr(),
                )
            };
            if rc != 0 {
                return Err(format!("rad_tt_muse_verify_tree failed rc={rc} seq={seq_id} b={b} pos0={pos0}"));
            }
            Ok(preds)
        }
        #[cfg(not(unix))]
        {
            let _ = (seq_id, tok_ids, parents, depths, anc_masks, pos0);
            Err("rad_tt_muse unsupported on this platform".to_string())
        }
    }

    pub fn commit_tree(&self, seq_id: usize, path: &[i32], pos0: usize) -> Result<(), String> {
        #[cfg(unix)]
        {
            let _g = self.lock.lock().map_err(|_| "tt_muse lock poisoned".to_string())?;
            let ops = load_muse_ops().ok_or_else(|| "rad_tt_muse ops unavailable".to_string())?;
            let rc = unsafe {
                (ops.commit_tree)(self.handle, seq_id as i32, path.as_ptr(), path.len() as i32, pos0 as i32)
            };
            if rc != 0 {
                return Err(format!("rad_tt_muse_commit_tree failed rc={rc} seq={seq_id} n_acc={}", path.len()));
            }
            Ok(())
        }
        #[cfg(not(unix))]
        {
            let _ = (seq_id, path, pos0);
            Err("rad_tt_muse unsupported on this platform".to_string())
        }
    }

    pub fn dstreamer_draft(&self, seq_id: usize, anchor_tok: i32, pos0: usize, k_len: usize) -> Result<Vec<i32>, String> {
        #[cfg(unix)]
        {
            let _g = self.lock.lock().map_err(|_| "tt_muse lock poisoned".to_string())?;
            let ops = load_muse_ops().ok_or_else(|| "rad_tt_muse ops unavailable".to_string())?;
            let mut out = vec![0i32; k_len];
            let rc = unsafe {
                (ops.dstreamer_draft)(self.handle, seq_id as i32, anchor_tok, pos0 as i32, k_len as i32, out.as_mut_ptr())
            };
            if rc < 0 {
                return Err(format!("rad_tt_muse_dstreamer_draft failed rc={rc} seq={seq_id} k={k_len} pos0={pos0}"));
            }
            if rc > 0 && (rc as usize) < out.len() {
                out.truncate(rc as usize);
            }
            Ok(out)
        }
        #[cfg(not(unix))]
        {
            let _ = (seq_id, anchor_tok, pos0, k_len);
            Err("rad_tt_muse unsupported on this platform".to_string())
        }
    }

    pub fn dstreamer_draft_tree(
        &self,
        seq_id: usize,
        anchor_tok: i32,
        pos0: usize,
        tree_b: usize,
        max_total: usize,
    ) -> Result<Option<(Vec<i32>, Vec<i32>, Vec<i32>, Vec<u64>)>, String> {
        #[cfg(unix)]
        {
            let _g = self.lock.lock().map_err(|_| "tt_muse lock poisoned".to_string())?;
            let ops = load_muse_ops().ok_or_else(|| "rad_tt_muse ops unavailable".to_string())?;
            let Some(f) = ops.dstreamer_draft_tree else {
                return Ok(None);
            };
            let cap = max_total.max(tree_b).clamp(1, 32);
            let mut toks = vec![0i32; cap];
            let mut parents = vec![0i32; cap];
            let mut depths = vec![0i32; cap];
            let mut anc = vec![0u64; cap];
            let rc = unsafe {
                f(
                    self.handle,
                    seq_id as i32,
                    anchor_tok,
                    pos0 as i32,
                    tree_b as i32,
                    cap as i32,
                    toks.as_mut_ptr(),
                    parents.as_mut_ptr(),
                    depths.as_mut_ptr(),
                    anc.as_mut_ptr(),
                )
            };
            if rc < 0 {
                return Err(format!("rad_tt_muse_dstreamer_draft_tree failed rc={rc}"));
            }
            let n = (rc as usize).clamp(1, cap);
            toks.truncate(n);
            parents.truncate(n);
            depths.truncate(n);
            anc.truncate(n);
            Ok(Some((toks, parents, depths, anc)))
        }
        #[cfg(not(unix))]
        {
            let _ = (seq_id, anchor_tok, pos0, tree_b, max_total);
            Ok(None)
        }
    }

    pub fn dstreamer_draft_multi_1step(
        &self,
        seq_ids: &[i32],
        anchor_toks: &[i32],
        pos0s: &[i32],
    ) -> Result<Option<Vec<i32>>, String> {
        let n = seq_ids.len();
        if n == 0 || n > 16 || anchor_toks.len() != n || pos0s.len() != n {
            return Err(format!("invalid dstreamer_draft_multi_1step args n={n}"));
        }
        #[cfg(unix)]
        {
            if !self.has_dstreamer() {
                return Ok(None);
            }
            let _g = self.lock.lock().map_err(|_| "tt_muse lock poisoned".to_string())?;
            let ops = load_muse_ops().ok_or_else(|| "rad_tt_muse ops unavailable".to_string())?;
            let Some(f) = ops.dstreamer_draft_multi else {
                return Ok(None);
            };
            let mut out = vec![0i32; n];
            let rc = unsafe {
                f(self.handle, seq_ids.as_ptr(), anchor_toks.as_ptr(), pos0s.as_ptr(), n as i32, out.as_mut_ptr())
            };
            if rc < 0 {
                return Err(format!("rad_tt_muse_dstreamer_draft_multi failed rc={rc} n={n}"));
            }
            Ok(Some(out))
        }
        #[cfg(not(unix))]
        {
            let _ = (seq_ids, anchor_toks, pos0s);
            Ok(None)
        }
    }

    pub fn dstreamer_draft_multi_k(
        &self,
        seq_ids: &[i32],
        anchor_toks: &[i32],
        pos0s: &[i32],
        k_lens: &[i32],
    ) -> Result<Option<Vec<Vec<i32>>>, String> {
        let n = seq_ids.len();
        if n == 0 || n > 8 || anchor_toks.len() != n || pos0s.len() != n || k_lens.len() != n {
            return Err(format!("invalid dstreamer_draft_multi_k args n={n}"));
        }
        #[cfg(unix)]
        {
            if !self.has_dstreamer() {
                return Ok(None);
            }
            let _g = self.lock.lock().map_err(|_| "tt_muse lock poisoned".to_string())?;
            let ops = load_muse_ops().ok_or_else(|| "rad_tt_muse ops unavailable".to_string())?;
            let Some(f) = ops.dstreamer_draft_multi_k else {
                return Ok(None);
            };
            let mut raw = vec![0i32; n * 3];
            let rc = unsafe {
                f(
                    self.handle,
                    seq_ids.as_ptr(),
                    anchor_toks.as_ptr(),
                    pos0s.as_ptr(),
                    k_lens.as_ptr(),
                    n as i32,
                    raw.as_mut_ptr(),
                )
            };
            if rc < 0 {
                return Err(format!("rad_tt_muse_dstreamer_draft_multi_k failed rc={rc} n={n}"));
            }
            let mut chains = Vec::with_capacity(n);
            for u in 0..n {
                let ku = (k_lens[u] as usize).clamp(1, 4);
                let mut ch = Vec::with_capacity(ku);
                ch.push(anchor_toks[u]);
                for s in 0..(ku - 1) {
                    ch.push(raw[u * 3 + s]);
                }
                chains.push(ch);
            }
            Ok(Some(chains))
        }
        #[cfg(not(unix))]
        {
            let _ = (seq_ids, anchor_toks, pos0s, k_lens);
            Ok(None)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn commit_and_draft_tree(
        &self,
        seq_id: usize,
        path: &[i32],
        commit_pos0: usize,
        anchor_tok: i32,
        draft_pos0: usize,
        tree_b: usize,
        max_total: usize,
    ) -> Result<Option<(Vec<i32>, Vec<i32>, Vec<i32>, Vec<u64>)>, String> {
        #[cfg(unix)]
        {
            if !self.has_dstreamer() || path.is_empty() {
                return Ok(None);
            }
            let _g = self.lock.lock().map_err(|_| "tt_muse lock poisoned".to_string())?;
            let ops = load_muse_ops().ok_or_else(|| "rad_tt_muse ops unavailable".to_string())?;
            let Some(f) = ops.commit_and_draft_tree else {
                return Ok(None);
            };
            let cap = max_total.max(tree_b).clamp(1, 32);
            let mut toks = vec![0i32; cap];
            let mut parents = vec![0i32; cap];
            let mut depths = vec![0i32; cap];
            let mut anc = vec![0u64; cap];
            let rc = unsafe {
                f(
                    self.handle,
                    seq_id as i32,
                    path.as_ptr(),
                    path.len() as i32,
                    commit_pos0 as i32,
                    anchor_tok,
                    draft_pos0 as i32,
                    tree_b as i32,
                    cap as i32,
                    toks.as_mut_ptr(),
                    parents.as_mut_ptr(),
                    depths.as_mut_ptr(),
                    anc.as_mut_ptr(),
                )
            };
            if rc < 0 {
                return Err(format!("rad_tt_muse_commit_and_draft_tree failed rc={rc}"));
            }
            let n = (rc as usize).clamp(1, cap);
            toks.truncate(n);
            parents.truncate(n);
            depths.truncate(n);
            anc.truncate(n);
            Ok(Some((toks, parents, depths, anc)))
        }
        #[cfg(not(unix))]
        {
            let _ = (seq_id, path, commit_pos0, anchor_tok, draft_pos0, tree_b, max_total);
            Ok(None)
        }
    }
}

impl Drop for TtMuseEngine {
    fn drop(&mut self) {
        #[cfg(unix)]
        if self.handle > 0 {
            if let Some(ops) = load_muse_ops() {
                unsafe {
                    (ops.destroy)(self.handle);
                }
            }
        }
    }
}
