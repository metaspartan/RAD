use anyhow::Result;
use rad_hip::DevBuf;
use crate::arch::ops_ext;
use crate::arch::standard::{StandardLlm, StdAttn, StdFfn};
use crate::ops;
use crate::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, LinearFormat};

#[cfg(not(target_os = "macos"))]
type RocmQkvgB4Fn = unsafe extern "C" fn(
    rad_hip::HipStream,
    *const u8,
    *const u8,
    *const u8,
    *const u8,
    *const core::ffi::c_void,
    *mut f32,
    *mut f32,
    *mut f32,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    i32,
) -> i32;

#[cfg(target_os = "linux")]
unsafe fn lookup_tree_dyn_sym(name: &[u8]) -> *const core::ffi::c_void {
    extern "C" {
        fn dlsym(handle: *mut core::ffi::c_void, symbol: *const i8) -> *mut core::ffi::c_void;
    }
    dlsym(core::ptr::null_mut(), name.as_ptr() as *const i8) as *const core::ffi::c_void
}

#[cfg(all(not(target_os = "macos"), not(target_os = "linux")))]
unsafe fn lookup_tree_dyn_sym(_name: &[u8]) -> *const core::ffi::c_void {
    core::ptr::null()
}

#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn call_rocm_qkvg_q4_b4(
    s: rad_hip::HipStream,
    wq: *const u8,
    wk: *const u8,
    wv: *const u8,
    wg: *const u8,
    xq: *const core::ffi::c_void,
    q_out: *mut f32,
    k_out: *mut f32,
    v_out: *mut f32,
    g_out: *mut f32,
    n_q: i32,
    n_kv: i32,
    n_g: i32,
    k_dim: i32,
    b: i32,
) -> i32 {
    static FN_PTR: std::sync::OnceLock<Option<RocmQkvgB4Fn>> = std::sync::OnceLock::new();
    let f = *FN_PTR.get_or_init(|| {
        let p = lookup_tree_dyn_sym(b"rad_llm_qkvg_q4_b4\0");
        if p.is_null() {
            None
        } else {
            Some(core::mem::transmute::<*const core::ffi::c_void, RocmQkvgB4Fn>(p))
        }
    });
    if let Some(func) = f {
        func(s, wq, wk, wv, wg, xq, q_out, k_out, v_out, g_out, n_q, n_kv, n_g, k_dim, b)
    } else {
        1
    }
}

pub struct GdnTreeLayerSaved {
    pub layer_idx: usize,
    pub qkv_raw: DevBuf,
    pub qkv_conv: DevBuf,
    pub alpha: DevBuf,
    pub beta: DevBuf,
}

pub struct ShortConvTreeSaved {
    pub layer_idx: usize,
    pub saved_state: DevBuf,
    pub bcx_saved: DevBuf,
    pub l_cache: usize,
    pub sc_dim: usize,
}

pub struct PendingMultiGdn {
    pub bank: usize,
    pub seqs: Vec<usize>,
    pub offsets: Vec<usize>,
    pub acc_lens: Vec<usize>,
    pub path: Option<Vec<i32>>,
}

#[derive(Debug, Clone, Copy)]
pub struct TargetKvView {
    pub k_ptr: *const core::ffi::c_void,
    pub v_ptr: *const core::ffi::c_void,
    pub kv_len: usize,
    pub max_ctx: usize,
    pub kv_tq_bits: i32,
    pub rope_dim: i32,
    pub rope_neox: i32,
    pub rope_theta: f32,
    pub swa_window: i32,
}

pub struct StdTreeState {
    pub max_nodes: usize,
    pub d_parent: DevBuf,
    pub d_anc: DevBuf,
    pub d_path: DevBuf,
    pub d_out_toks: DevBuf,
    pub d_topk_vals: DevBuf,
    pub d_topk_ids: DevBuf,
    pub d_tree_logits: DevBuf,
    pub d_cap_feats: Option<DevBuf>,
    pub cap_n_layers: usize,
    pub cap_b: usize,
    pub tree_ssm: Option<DevBuf>,
    pub gdn_saved: Vec<GdnTreeLayerSaved>,
    pub gdn_saved_alt: Vec<GdnTreeLayerSaved>,
    pub gdn_cur_bank: usize,
    pub gdn_pending: Option<PendingMultiGdn>,
    pub d_prev_offs: DevBuf,
    pub d_prev_accs: DevBuf,
    pub d_cur_offs: DevBuf,
    pub d_cur_lens: DevBuf,
    pub d_verify_meta: DevBuf,
    pub d_multi_ptrs: DevBuf,
    pub d_multi_ptrs_seqs: Vec<usize>,
    pub sc_saved: Vec<ShortConvTreeSaved>,
    pub last_pos0: usize,
    pub last_b1_roll: bool,
    pub last_tree_tokens: Vec<i32>,
    pub verify_graphs: Vec<(usize, bool, usize, Vec<usize>, rad_hip::CapturedGraph)>,
    pub verify_graph_failed: Vec<(usize, bool, usize)>,
    pub verify_graph_warmed: Vec<(usize, bool, usize)>,
    pub commit_graphs: Vec<(usize, rad_hip::CapturedGraph)>,
    pub commit_graph_failed_mask: u64,
    pub multi_verify_graphs: Vec<(Vec<usize>, Vec<usize>, u64, bool, usize, Vec<usize>, rad_hip::CapturedGraph)>,
    pub multi_verify_warmed: Vec<(Vec<usize>, Vec<usize>, u64, bool, usize)>,
    pub multi_verify_failed: Vec<(Vec<usize>, Vec<usize>, u64, bool, usize)>,
    pub chain_meta_len: usize,
    pub draft_done_ev: rad_hip::HipEvent,
    pub h_pin_multi: Option<rad_hip::PinnedBuf>,
}

impl Drop for StdTreeState {
    fn drop(&mut self) {
        StandardLlm::unregister_kv_ring_range(self.d_multi_ptrs.ptr, self.d_multi_ptrs.len);
        if !self.draft_done_ev.is_null() {
            unsafe { let _ = rad_hip::hipEventDestroy(self.draft_done_ev); }
            self.draft_done_ev = std::ptr::null_mut();
        }
    }
}

impl StandardLlm {
    pub(super) fn use_hc_block_input_tap(&self) -> bool {
        if self.hc.is_none() {
            return false;
        }
        if let Ok(v) = std::env::var("RAD_DFLASH_TAP") {
            let s = v.trim().to_ascii_lowercase();
            if s == "output" {
                return false;
            }
            if s == "block-input" || s == "block_input" || s == "block" {
                return true;
            }
        }
        matches!(self.cfg.arch, crate::arch::ArchKind::Qwen4 | crate::arch::ArchKind::Qwen4Moe)
    }

    pub(super) fn detect_kv_tq_bits(head_dim: usize, load_lm_head: bool) -> i32 {
        if !load_lm_head || !matches!(head_dim, 64 | 128 | 256) {
            return 0;
        }
        let v = std::env::var("RAD_KV_CACHE").unwrap_or_default();
        match v.trim().to_ascii_lowercase().as_str() {
            "tq3" | "3" => 3,
            "tq4" | "4" => 4,
            _ => 0,
        }
    }

    pub(crate) fn kv_layer_bytes(max_ctx: usize, n_head_kv: usize, head_dim: usize, tq_bits: i32) -> (usize, usize) {
        if tq_bits == 3 || tq_bits == 4 {
            let dl = head_dim / 32;
            let kw = 1 + dl * (tq_bits as usize + 1);
            let vw = 1 + dl * (tq_bits as usize);
            (max_ctx * n_head_kv * kw * 4, max_ctx * n_head_kv * vw * 4)
        } else {
            let b = max_ctx * n_head_kv * head_dim * 2;
            (b, b)
        }
    }

    pub fn kv_mode_str(&self) -> &'static str {
        match self.kv_tq_bits {
            3 => "tq3",
            4 => "tq4",
            _ => "f16",
        }
    }

    pub fn kv_compression_ratio(&self) -> f32 {
        let f16_bytes = (self.cfg.head_dim * 4) as f32;
        let (kb, vb) = Self::kv_layer_bytes(1, 1, self.cfg.head_dim, self.kv_tq_bits);
        f16_bytes / ((kb + vb) as f32)
    }

    pub(super) fn run_kv_store_and_attn(
        &self,
        s: rad_hip::HipStream,
        kv_idx: usize,
        qn_ptr: *const f32,
        kn_ptr: *const f32,
        b: usize,
        kv_pos0: usize,
        layer_rope_dim: i32,
        layer_theta: f32,
        layer_neox: i32,
        layer_swa: i32,
        use_mask: i32,
        is_decode: bool,
        qsa_ready: bool,
    ) {
        let use_tq = self.kv_tq_bits > 0 && use_mask == 0;
        let d_p0 = if is_decode && self.graph_capturing { self.d_kv_pos.ptr as *const i32 } else { std::ptr::null() };
        unsafe {
            ops_ext::rad_llm_qk_norm_rope_kv(
                s,
                self.q_buf.ptr as *mut f32,
                self.k_buf.ptr as *mut f32,
                self.v_buf.ptr as *const f32,
                qn_ptr,
                kn_ptr,
                self.kv[kv_idx].k.ptr as *mut u16,
                self.kv[kv_idx].v.ptr as *mut u16,
                self.d_pos.ptr as *const i32,
                self.d_kv_pos.ptr as *const i32,
                b as i32,
                self.cfg.n_head as i32,
                self.cfg.n_head_kv as i32,
                self.cfg.head_dim as i32,
                layer_rope_dim,
                self.max_ctx as i32,
                layer_theta,
                self.cfg.rms_eps,
                layer_neox,
                self.cfg.norm_weight_offset,
                if use_tq { 0 } else { 1 },
            );
            if use_tq {
                ops_ext::rad_llm_tq_store_kv(
                    s,
                    self.k_buf.ptr as *const f32,
                    self.v_buf.ptr as *const f32,
                    self.kv[kv_idx].k.ptr as *mut u32,
                    self.kv[kv_idx].v.ptr as *mut u32,
                    self.d_kv_pos.ptr as *const i32,
                    b as i32,
                    self.cfg.n_head_kv as i32,
                    self.cfg.head_dim as i32,
                    self.kv_tq_bits,
                );
                if qsa_ready {
                    if let Some(ref qsa) = self.qsa {
                        if qsa.run_sparse_tq(s, self.q_buf.ptr as *const f32, self.kv[kv_idx].k.ptr as *const u32, self.kv[kv_idx].v.ptr as *const u32, std::ptr::null(), self.attn_out.ptr as *mut f32, d_p0, kv_pos0 as i32, b, self.cfg.n_head as i32, self.cfg.n_head_kv as i32, self.cfg.head_dim as i32, self.cfg.attn_logit_softcap, self.kv_tq_bits, false) {
                            return;
                        }
                    }
                }
                if is_decode && self.graph_capturing {
                    ops_ext::rad_llm_gqa_batch_tq_dpos(
                        s,
                        self.q_buf.ptr as *const f32,
                        self.kv[kv_idx].k.ptr as *const u32,
                        self.kv[kv_idx].v.ptr as *const u32,
                        std::ptr::null(),
                        self.attn_out.ptr as *mut f32,
                        self.d_kv_pos.ptr as *const i32,
                        1,
                        self.cfg.n_head as i32,
                        self.cfg.n_head_kv as i32,
                        self.cfg.head_dim as i32,
                        layer_swa,
                        self.cfg.attn_logit_softcap,
                        self.kv_tq_bits,
                        0,
                    );
                } else if is_decode {
                    ops_ext::rad_llm_gqa_decode_tq(
                        s,
                        self.q_buf.ptr as *const f32,
                        self.kv[kv_idx].k.ptr as *const u32,
                        self.kv[kv_idx].v.ptr as *const u32,
                        self.attn_out.ptr as *mut f32,
                        (kv_pos0 + 1) as i32,
                        self.cfg.n_head as i32,
                        self.cfg.n_head_kv as i32,
                        self.cfg.head_dim as i32,
                        layer_swa,
                        self.cfg.attn_logit_softcap,
                        self.kv_tq_bits,
                    );
                } else {
                    ops_ext::rad_llm_gqa_batch_tq(
                        s,
                        self.q_buf.ptr as *const f32,
                        self.kv[kv_idx].k.ptr as *const u32,
                        self.kv[kv_idx].v.ptr as *const u32,
                        std::ptr::null(),
                        self.attn_out.ptr as *mut f32,
                        kv_pos0 as i32,
                        b as i32,
                        self.cfg.n_head as i32,
                        self.cfg.n_head_kv as i32,
                        self.cfg.head_dim as i32,
                        layer_swa,
                        self.cfg.attn_logit_softcap,
                        self.kv_tq_bits,
                        0,
                    );
                }
            } else if qsa_ready && self.qsa.as_ref().map(|qsa| qsa.run_sparse_f16_ctx(s, self.q_buf.ptr as *const f32, self.kv[kv_idx].k.ptr as *const u16, self.kv[kv_idx].v.ptr as *const u16, std::ptr::null(), self.attn_out.ptr as *mut f32, d_p0, kv_pos0 as i32, b, self.cfg.n_head as i32, self.cfg.n_head_kv as i32, self.cfg.head_dim as i32, self.max_ctx, self.cfg.attn_logit_softcap, false)).unwrap_or(false) {
            } else if is_decode && self.graph_capturing {
                ops_ext::rad_llm_gqa_decode_dpos(
                    s,
                    self.q_buf.ptr as *const f32,
                    self.kv[kv_idx].k.ptr as *const u16,
                    self.kv[kv_idx].v.ptr as *const u16,
                    self.attn_out.ptr as *mut f32,
                    self.d_kv_pos.ptr as *const i32,
                    self.cfg.n_head as i32,
                    self.cfg.n_head_kv as i32,
                    self.cfg.head_dim as i32,
                    self.max_ctx as i32,
                    layer_swa,
                    self.cfg.attn_logit_softcap,
                );
            } else if is_decode {
                ops_ext::rad_llm_gqa_decode(
                    s,
                    self.q_buf.ptr as *const f32,
                    self.kv[kv_idx].k.ptr as *const u16,
                    self.kv[kv_idx].v.ptr as *const u16,
                    self.attn_out.ptr as *mut f32,
                    (kv_pos0 + 1) as i32,
                    self.cfg.n_head as i32,
                    self.cfg.n_head_kv as i32,
                    self.cfg.head_dim as i32,
                    self.max_ctx as i32,
                    layer_swa,
                    self.cfg.attn_logit_softcap,
                );
            } else {
                ops_ext::rad_llm_gqa_prefill(
                    s,
                    self.q_buf.ptr as *const f32,
                    self.kv[kv_idx].k.ptr as *const u16,
                    self.kv[kv_idx].v.ptr as *const u16,
                    self.d_mask.ptr as *const i32,
                    self.attn_out.ptr as *mut f32,
                    kv_pos0 as i32,
                    b as i32,
                    self.cfg.n_head as i32,
                    self.cfg.n_head_kv as i32,
                    self.cfg.head_dim as i32,
                    self.max_ctx as i32,
                    layer_swa,
                    self.cfg.attn_logit_softcap,
                    use_mask,
                );
            }
        }
    }

    pub fn supports_suffix_spec(&self) -> bool {
        self.layers.iter().all(|l| matches!(l.attn, StdAttn::Gqa(_) | StdAttn::Gdn(_) | StdAttn::ShortConv(_)))
    }

    pub(super) fn ensure_tree_state(&mut self, max_nodes: usize) -> Result<()> {
        let mut free_b: usize = 0;
        let mut total_b: usize = 0;
        let tight = unsafe { rad_hip::hipMemGetInfo(&mut free_b, &mut total_b) } == rad_hip::HIP_SUCCESS
            && (total_b <= (18usize << 30) || free_b < (2usize << 30));
        let cap = if tight { max_nodes.max(16) } else { max_nodes.max(160) };
        if let Some(ref st) = self.tree_state {
            if st.max_nodes >= cap {
                return Ok(());
            }
        }
        self.flush_pending_multi_gdn_commit();
        let mut max_ssm_elems = 0usize;
        let mut gdn_saved = Vec::new();
        let mut sc_saved = Vec::new();
        for (li, l) in self.layers.iter().enumerate() {
            match &l.attn {
                StdAttn::Gdn(gdn) => {
                    let ssm_e = gdn.n_v_heads * gdn.head_dim * gdn.head_dim;
                    if ssm_e > max_ssm_elems {
                        max_ssm_elems = ssm_e;
                    }
                    let conv_dim = gdn.n_k_heads * gdn.head_dim * 2 + gdn.n_v_heads * gdn.head_dim;
                    gdn_saved.push(GdnTreeLayerSaved {
                        layer_idx: li,
                        qkv_raw: dev_alloc(cap * conv_dim * 4)?,
                        qkv_conv: dev_alloc(cap * conv_dim * 4)?,
                        alpha: dev_alloc(cap * gdn.n_v_heads * 4)?,
                        beta: dev_alloc(cap * gdn.n_v_heads * 4)?,
                    });
                }
                StdAttn::ShortConv(sc) => {
                    let sc_dim = sc.out_proj.n_in;
                    let st_elems = (sc.l_cache.saturating_sub(1)).max(1) * sc_dim;
                    sc_saved.push(ShortConvTreeSaved {
                        layer_idx: li,
                        saved_state: dev_alloc(st_elems * 4)?,
                        bcx_saved: dev_alloc(cap * sc.in_proj.n_out * 4)?,
                        l_cache: sc.l_cache,
                        sc_dim,
                    });
                }
                _ => {}
            }
        }
        let tree_ssm = if max_ssm_elems > 0 {
            Some(dev_alloc(cap * max_ssm_elems * 4)?)
        } else {
            None
        };
        self.tree_state = Some(StdTreeState {
            max_nodes: cap,
            d_parent: dev_alloc(cap * 4)?,
            d_anc: dev_alloc(cap * 8)?,
            d_path: dev_alloc(cap * 4)?,
            d_out_toks: dev_alloc(cap * 4)?,
            d_topk_vals: dev_alloc(cap * 64 * 4)?,
            d_topk_ids: dev_alloc(cap * 64 * 4)?,
            d_tree_logits: dev_alloc(cap * self.cfg.vocab_size * 4)?,
            d_cap_feats: None,
            cap_n_layers: 0,
            cap_b: 0,
            tree_ssm,
            gdn_saved,
            gdn_saved_alt: Vec::new(),
            gdn_cur_bank: 0,
            gdn_pending: None,
            d_prev_offs: dev_alloc(256 * 4)?,
            d_prev_accs: dev_alloc(256 * 4)?,
            d_cur_offs: dev_alloc(256 * 4)?,
            d_cur_lens: dev_alloc(256 * 4)?,
            d_verify_meta: dev_alloc(1024 * 4)?,
            d_multi_ptrs: {
                let buf = dev_alloc((self.layers.len() * 64 + self.ple.as_ref().map(|p| p.layers.len()).unwrap_or(0) * 16 + 16).max(64) * 8)?;
                let swa_ring = self.swa_ring_cap();
                if swa_ring > 0 && swa_ring < self.max_ctx {
                    let base = buf.ptr as *mut u64;
                    for li in 0..self.layers.len() {
                        if self.cfg.layer_is_swa.get(self.layer_offset + li).copied().unwrap_or(false) {
                            let k_slot_ptr = unsafe { base.add(li * 64) as *mut core::ffi::c_void };
                            let v_slot_ptr = unsafe { base.add(li * 64 + 16) as *mut core::ffi::c_void };
                            Self::register_kv_ring(k_slot_ptr, v_slot_ptr, swa_ring);
                        }
                    }
                }
                buf
            },
            d_multi_ptrs_seqs: Vec::new(),
            sc_saved,
            last_pos0: 0,
            last_b1_roll: false,
            last_tree_tokens: Vec::new(),
            verify_graphs: Vec::new(),
            verify_graph_failed: Vec::new(),
            verify_graph_warmed: Vec::new(),
            commit_graphs: Vec::new(),
            commit_graph_failed_mask: 0,
            multi_verify_graphs: Vec::new(),
            multi_verify_warmed: Vec::new(),
            multi_verify_failed: Vec::new(),
            chain_meta_len: 0,
            draft_done_ev: {
                #[allow(unused_mut)]
                let mut ev: rad_hip::HipEvent = std::ptr::null_mut();
                #[cfg(not(target_os = "macos"))]
                unsafe { let _ = rad_hip::hipEventCreateWithFlags(&mut ev, 2); }
                ev
            },
            h_pin_multi: rad_hip::PinnedBuf::new(2048 * 4).ok(),
        });
        Ok(())
    }

    pub fn embed_tokens_into_dev(&self, d_toks: *const i32, dst_f32: *mut f32, b: usize) -> Result<()> {
        self.embed_tokens_into_dev_on(self.stream, d_toks, dst_f32, b)?;
        unsafe { rad_hip::hipStreamSynchronize(self.stream) };
        Ok(())
    }

    pub fn embed_tokens_into_dev_on(
        &self,
        stream: rad_hip::HipStream,
        d_toks: *const i32,
        dst_f32: *mut f32,
        b: usize,
    ) -> Result<()> {
        if let Some(ref he) = self.host_embd {
            let mut host_toks = vec![0i32; b];
            unsafe {
                let rc_s = rad_hip::hipStreamSynchronize(stream);
                if rc_s != rad_hip::HIP_SUCCESS {
                    anyhow::bail!("embed_tokens_into_dev_on sync failed rc={rc_s}");
                }
                let rc_c = rad_hip::hipMemcpy(
                    host_toks.as_mut_ptr() as *mut core::ffi::c_void,
                    d_toks as *const core::ffi::c_void,
                    b * 4,
                    rad_hip::HIP_MEMCPY_DEVICE_TO_HOST,
                );
                if rc_c != rad_hip::HIP_SUCCESS {
                    anyhow::bail!("embed_tokens_into_dev_on d2h failed rc={rc_c}");
                }
            }
            return he.lookup_batch_to_raw_dev(stream, &host_toks, dst_f32);
        }
        let rc = unsafe {
            ops_ext::rad_llm_embed_lookup(
                stream,
                self.tok_embd.ptr as *const u8,
                d_toks,
                dst_f32,
                self.cfg.n_embd as i32,
                b as i32,
                self.tok_embd_fmt,
                self.cfg.embd_scale,
            )
        };
        if rc != 0 {
            anyhow::bail!("rad_llm_embed_lookup failed rc={rc}");
        }
        if let Some(ref ones) = self.embed_norm_ones {
            unsafe {
                ops_ext::rad_llm_rmsnorm(
                    stream,
                    dst_f32 as *const f32,
                    ones.ptr as *const f32,
                    dst_f32,
                    self.cfg.n_embd as i32,
                    b as i32,
                    self.cfg.rms_eps,
                    0.0,
                );
            }
        }
        Ok(())
    }

    pub fn embed_tokens_raw_into_dev_on(
        &self,
        stream: rad_hip::HipStream,
        d_toks: *const i32,
        dst_f32: *mut f32,
        b: usize,
    ) -> Result<()> {
        if let Some(ref he) = self.host_embd {
            let mut host_toks = vec![0i32; b];
            unsafe {
                let rc_s = rad_hip::hipStreamSynchronize(stream);
                if rc_s != rad_hip::HIP_SUCCESS {
                    anyhow::bail!("embed_tokens_raw_into_dev_on sync failed rc={rc_s}");
                }
                let rc_c = rad_hip::hipMemcpy(
                    host_toks.as_mut_ptr() as *mut core::ffi::c_void,
                    d_toks as *const core::ffi::c_void,
                    b * 4,
                    rad_hip::HIP_MEMCPY_DEVICE_TO_HOST,
                );
                if rc_c != rad_hip::HIP_SUCCESS {
                    anyhow::bail!("embed_tokens_raw_into_dev_on d2h failed rc={rc_c}");
                }
            }
            return he.lookup_batch_to_raw_dev(stream, &host_toks, dst_f32);
        }
        let rc = unsafe {
            ops_ext::rad_llm_embed_lookup(
                stream,
                self.tok_embd.ptr as *const u8,
                d_toks,
                dst_f32,
                self.cfg.n_embd as i32,
                b as i32,
                self.tok_embd_fmt,
                self.cfg.embd_scale,
            )
        };
        if rc != 0 {
            anyhow::bail!("rad_llm_embed_lookup failed rc={rc}");
        }
        Ok(())
    }

    pub fn sync_stream(&self) {
        unsafe { rad_hip::hipStreamSynchronize(self.stream) };
    }

    pub fn prefill_with_capture(
        &mut self,
        tokens: &[i32],
        target_layer_ids: &[usize],
    ) -> Result<(i32, Vec<f32>)> {
        if tokens.is_empty() {
            anyhow::bail!("empty prompt");
        }
        if self.tt_muse().is_some() || self.tt_qwen4.is_some() {
            if !target_layer_ids.is_empty() {
                anyhow::bail!("prefill_with_capture unsupported on native tt engine");
            }
            let tok = self.prefill(tokens)?;
            return Ok((tok, Vec::new()));
        }
        self.reset();
        let n_embd = self.cfg.n_embd;
        let n_cap = target_layer_ids.len();
        let total = tokens.len();
        let mut concat_feats = vec![0.0f32; total * n_cap * n_embd];
        let mut off = 0usize;
        while off < total {
            let chunk = (total - off).min(self.max_batch);
            let pos_ids: Vec<i32> = (off..off + chunk).map(|i| i as i32).collect();
            let mut cap: Vec<(usize, Vec<f32>)> = target_layer_ids
                .iter()
                .map(|&lid| (lid + 1, Vec::new()))
                .collect();
            self.forward_chunk_ext(Some(&tokens[off..off + chunk]), None, &pos_ids, off, None, Some(&mut cap), None)?;
            for t in 0..chunk {
                let dst_tok = (off + t) * n_cap * n_embd;
                for (ci, (_, buf)) in cap.iter().enumerate() {
                    let src_off = t * n_embd;
                    let dst_off = dst_tok + ci * n_embd;
                    concat_feats[dst_off..dst_off + n_embd].copy_from_slice(&buf[src_off..src_off + n_embd]);
                }
            }
            off += chunk;
            self.pos = off;
        }
        let last_chunk_len = ((total - 1) % self.max_batch) + 1;
        let first_tok = self.compute_last_logits_and_argmax(last_chunk_len - 1)?;
        Ok((first_tok, concat_feats))
    }

    pub fn verify_ubtree(
        &mut self,
        tree_tokens: &[i32],
        tree_parents: &[i32],
        tree_depths: &[i32],
        tree_anc: &[u64],
        target_layer_ids: &[usize],
    ) -> Result<Vec<i32>> {
        self.verify_ubtree_ext(tree_tokens, tree_parents, tree_depths, tree_anc, target_layer_ids, None)
    }

    pub fn verify_ubtree_sampled(
        &mut self,
        tree_tokens: &[i32],
        tree_parents: &[i32],
        tree_depths: &[i32],
        tree_anc: &[u64],
        target_layer_ids: &[usize],
        sample_cfg: Option<(f32, i32, f32, f32, u64)>,
    ) -> Result<Vec<i32>> {
        self.verify_ubtree_ext(tree_tokens, tree_parents, tree_depths, tree_anc, target_layer_ids, sample_cfg)
    }

    fn verify_ubtree_ext(
        &mut self,
        tree_tokens: &[i32],
        tree_parents: &[i32],
        tree_depths: &[i32],
        tree_anc: &[u64],
        target_layer_ids: &[usize],
        sample_cfg: Option<(f32, i32, f32, f32, u64)>,
    ) -> Result<Vec<i32>> {
        if let Some(tt) = self.tt_muse() {
            if sample_cfg.map(|(t, ..)| t > 1e-5).unwrap_or(false) {
                anyhow::bail!("tt_muse native verify_tree requires greedy sampling");
            }
            let b = tree_tokens.len();
            if b == 0 || b > 32 {
                anyhow::bail!("tt_muse verify_tree supports 1..=32 nodes, got {b}");
            }
            let pos0 = self.pos;
            let preds = tt
                .verify_tree(0, tree_tokens, tree_parents, tree_depths, tree_anc, pos0)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            self.tt_last_pos0 = pos0;
            self.tt_last_tree_tokens.clear();
            self.tt_last_tree_tokens.extend_from_slice(tree_tokens);
            return Ok(preds);
        }
        if let Some(tt) = self.tt_qwen4.clone() {
            let b = tree_tokens.len();
            if b == 0 || b > 32 {
                anyhow::bail!("tt_qwen4 verify_tree supports 1..=32 nodes, got {b}");
            }
            let pos0 = self.pos;
            let ple_emb = self.tt_gather_ple_tree(0, tree_tokens, tree_parents);
            let preds = if let Some((temp, top_k, top_p, min_p, seed)) = sample_cfg {
                if temp > 1e-5 {
                    tt.verify_tree_sampled(
                        0,
                        tree_tokens,
                        tree_parents,
                        tree_depths,
                        tree_anc,
                        &ple_emb,
                        pos0,
                        temp,
                        top_k,
                        top_p,
                        min_p,
                        seed,
                    )
                    .map_err(|e| anyhow::anyhow!("{e}"))?
                } else {
                    tt.verify_tree(0, tree_tokens, tree_parents, tree_depths, tree_anc, &ple_emb, pos0)
                        .map_err(|e| anyhow::anyhow!("{e}"))?
                }
            } else {
                tt.verify_tree(0, tree_tokens, tree_parents, tree_depths, tree_anc, &ple_emb, pos0)
                    .map_err(|e| anyhow::anyhow!("{e}"))?
            };
            self.tt_last_pos0 = pos0;
            self.tt_last_tree_tokens.clear();
            self.tt_last_tree_tokens.extend_from_slice(tree_tokens);
            return Ok(preds);
        }
        self.seq0_clean = false;
        let b = tree_tokens.len();
        let is_linear_chain = b > 0 && (0..b).all(|i| tree_parents[i] == i as i32 - 1);
        let has_gdn = self.layers.iter().any(|l| matches!(l.attn, StdAttn::Gdn(_)));
        let all_gdn_roll = has_gdn
            && self.layers.iter().all(|l| match &l.attn {
                StdAttn::Gdn(g) => g.head_dim == 128 && g.d_conv == 4,
                _ => true,
            });
        let can_roll_b1 = all_gdn_roll
            && (is_linear_chain || b <= 64)
            && std::env::var("RAD_GDN_B1_ROLL").map(|v| v != "0").unwrap_or(true);
        let max_b_allowed = if is_linear_chain && (!has_gdn || can_roll_b1) { 256 } else { 64 };
        if b == 0 || b > max_b_allowed || b > self.max_batch {
            anyhow::bail!("invalid tree size {b}");
        }
        if self.pos + b > self.max_ctx {
            anyhow::bail!("tree verify exceeds max_ctx");
        }
        self.ensure_tree_state(b)?;
        let owned_taps: Vec<usize> = if target_layer_ids.is_empty() && !self.anchor_tap_layers.is_empty() {
            self.anchor_tap_layers.clone()
        } else {
            Vec::new()
        };
        let target_layer_ids: &[usize] = if !owned_taps.is_empty() {
            &owned_taps
        } else {
            target_layer_ids
        };
        let pos0 = self.pos;
        let s = self.stream;
        let n_embd = self.cfg.n_embd;
        let n_cap = target_layer_ids.len();
        let pos_ids: Vec<i32> = tree_depths.iter().map(|&d| (pos0 as i32) + d).collect();
        let kv_pos: Vec<i32> = (0..b).map(|i| (pos0 + i) as i32).collect();
        if can_roll_b1 {
            self.ensure_gdn_saved_alt()?;
            let pend_ok = self.tree_state.as_ref().and_then(|st| st.gdn_pending.as_ref()).map(|p| p.seqs.len() == 1 && p.seqs[0] == 0).unwrap_or(false);
            if !pend_ok { self.flush_pending_multi_gdn_commit(); }
        } else {
            self.flush_pending_multi_gdn_commit();
        }
        let use_packed_t = b <= 128;
        let (roll_mode, use_tree_roll) = {
            if !use_packed_t {
                let tb = unsafe { std::slice::from_raw_parts(tree_tokens.as_ptr() as *const u8, b * 4) };
                let pb = unsafe { std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, b * 4) };
                let kb = unsafe { std::slice::from_raw_parts(kv_pos.as_ptr() as *const u8, b * 4) };
                dev_copy_from(&mut self.d_toks, tb, Some(s))?;
                dev_copy_from(&mut self.d_pos, pb, Some(s))?;
                dev_copy_from(&mut self.d_kv_pos, kb, Some(s))?;
            }
            let st = self.tree_state.as_mut().unwrap();
            let need_cap_bytes = st.max_nodes * n_cap * n_embd * 4;
            if st.d_cap_feats.as_ref().map(|buf| buf.len < need_cap_bytes).unwrap_or(true) || st.cap_n_layers < n_cap {
                st.d_cap_feats = Some(dev_alloc(need_cap_bytes.max(16))?);
                st.cap_n_layers = n_cap;
                st.verify_graphs.clear();
                st.verify_graph_warmed.clear();
                st.multi_verify_graphs.clear();
                st.multi_verify_warmed.clear();
            }
            st.cap_b = b;
            st.last_pos0 = pos0;
            st.last_b1_roll = can_roll_b1 && !st.gdn_saved_alt.is_empty();
            st.last_tree_tokens.clear();
            st.last_tree_tokens.extend_from_slice(tree_tokens);
            if use_packed_t {
                let stride = if b <= 64 { 64usize } else { 128usize };
                let meta_len = if b <= 64 { 450usize } else { 898usize };
                let mut meta = [0i32; 898];
                for i in 0..b {
                    meta[i] = tree_tokens[i];
                    meta[stride + i] = pos_ids[i];
                    meta[stride * 2 + i] = kv_pos[i];
                    meta[stride * 3 + i] = tree_parents[i];
                    let a = tree_anc[i];
                    meta[stride * 4 + i * 2] = (a & 0xFFFF_FFFF) as u32 as i32;
                    meta[stride * 4 + i * 2 + 1] = ((a >> 32) & 0xFFFF_FFFF) as u32 as i32;
                }
                let (rm, tr_roll) = if st.last_b1_roll {
                    let (po, pa, p_path) = if let Some(p) = st.gdn_pending.take() {
                        (p.offsets[0] as i32, p.acc_lens[0] as i32, p.path)
                    } else {
                        (0i32, 0i32, None)
                    };
                    let prev_has_tree = p_path.is_some();
                    if let Some(ref pv) = p_path {
                        let plen = pv.len().min(stride);
                        for k in 0..plen {
                            meta[stride * 6 + k] = pv[k];
                        }
                    } else {
                        let plen = (pa.max(0) as usize).min(stride);
                        for k in 0..plen {
                            meta[stride * 6 + k] = k as i32;
                        }
                    }
                    meta[stride * 7] = po;
                    meta[stride * 7 + 1] = pa;
                    (1 + st.gdn_cur_bank, !is_linear_chain || prev_has_tree)
                } else {
                    (0, false)
                };
                let meta_bytes = meta_len * 4;
                let used_pin_vm = if let Some(ref pin) = st.h_pin_multi {
                    if pin.len >= 2048 + meta_bytes {
                        unsafe {
                            let dst_h = (pin.ptr as *mut u8).add(2048);
                            std::ptr::copy_nonoverlapping(meta.as_ptr() as *const u8, dst_h, meta_bytes);
                            let rc = rad_hip::hipMemcpyAsync(st.d_verify_meta.ptr, dst_h as *const core::ffi::c_void, meta_bytes, rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, s);
                            rc == rad_hip::HIP_SUCCESS
                        }
                    } else {
                        false
                    }
                } else {
                    false
                };
                if !used_pin_vm {
                    let mb = unsafe { std::slice::from_raw_parts(meta.as_ptr() as *const u8, meta_bytes) };
                    dev_copy_from(&mut st.d_verify_meta, mb, Some(s))?;
                }
                (rm, tr_roll)
            } else {
                let parb = unsafe { std::slice::from_raw_parts(tree_parents.as_ptr() as *const u8, b * 4) };
                let ancb = unsafe { std::slice::from_raw_parts(tree_anc.as_ptr() as *const u8, b * 8) };
                st.chain_meta_len = 0;
                dev_copy_from(&mut st.d_parent, parb, Some(s))?;
                if b <= 64 {
                    dev_copy_from(&mut st.d_anc, ancb, Some(s))?;
                }
                if st.last_b1_roll {
                    let (po, pa) = if let Some(p) = st.gdn_pending.take() {
                        (p.offsets[0] as i32, p.acc_lens[0] as i32)
                    } else {
                        (0i32, 0i32)
                    };
                    let pob = po.to_le_bytes();
                    let pab = pa.to_le_bytes();
                    dev_copy_from(&mut st.d_prev_offs, &pob, Some(s))?;
                    dev_copy_from(&mut st.d_prev_accs, &pab, Some(s))?;
                    (1 + st.gdn_cur_bank, false)
                } else {
                    (0, false)
                }
            }
        };
        if let Some(ref mut ple) = self.ple {
            if ple.ensure_tree_bufs(b)? {
                if let Some(st) = self.tree_state.as_mut() {
                    st.verify_graphs.clear();
                    st.verify_graph_warmed.clear();
                    st.commit_graphs.clear();
                    st.multi_verify_graphs.clear();
                    st.multi_verify_warmed.clear();
                }
            }
            ple.prepare_tree(s, tree_tokens, tree_parents)?;
        }
        let has_shortconv = self.layers.iter().any(|l| matches!(l.attn, StdAttn::ShortConv(_)));
        if has_shortconv && !is_linear_chain {
            anyhow::bail!("ShortConv verify only supports linear chains");
        }
        let all_moe_gpu = self.layers.iter().all(|l| !matches!(l.ffn, StdFfn::Moe(_)));
        let screen_in_body = sample_cfg.is_none() && self.can_screen_lm_head(b);
        let graph_b_ok = if !cfg!(target_os = "macos") {
            if self.kv_tq_bits > 0 {
                b <= 32
            } else {
                b <= 32 || b == 48 || b == 64
            }
        } else {
            b <= 32 || b == 48 || b == 64 || b == 96 || b == 104 || b == 128
        };
        let can_graph = !cfg!(target_os = "macos")
            && self.tp_world <= 1
            && graph_b_ok
            && !has_shortconv
            && all_moe_gpu
            && std::env::var("RAD_STD_NO_GRAPH").map(|v| v != "1").unwrap_or(true);
        let short_qsa = self.qsa.as_ref().map(|q| pos0 + b <= q.top_k_blocks * q.kpool).unwrap_or(false);
        let dec_tk = crate::arch::standard::DECODE_MOE_TOPK.load(std::sync::atomic::Ordering::Relaxed);
        #[cfg(target_os = "macos")]
        let l0_hot = if !can_graph
            && self.hc.as_ref().and_then(|h| h.l0_table.as_ref()).map_or(false, |(_, v)| {
                tree_tokens.len() == b && tree_tokens.iter().all(|&t| t >= 0 && (t as usize) < *v)
            })
        {
            64
        } else {
            0
        };
        #[cfg(not(target_os = "macos"))]
        let l0_hot = 0usize;
        let roll_mode = roll_mode | if short_qsa { 4 } else { 0 } | if use_packed_t { 8 } else { 0 } | if use_tree_roll { 16 } else { 0 } | if is_linear_chain { 32 } else { 0 } | l0_hot | (dec_tk << 8);
        let mut ran_graph = false;
        let mut screened_done = false;
        if can_graph {
            let gkey = (b, screen_in_body, roll_mode);
            let have_graph = self.tree_state.as_ref().map(|st| {
                st.verify_graphs.iter().any(|(gb, gsc, grm, gids, _)| *gb == b && *gsc == screen_in_body && *grm == roll_mode && gids.as_slice() == target_layer_ids)
            }).unwrap_or(false);
            let failed = self.tree_state.as_ref().map(|st| st.verify_graph_failed.contains(&gkey)).unwrap_or(false);
            let warmed = self.tree_state.as_ref().map(|st| st.verify_graph_warmed.contains(&gkey)).unwrap_or(false);
            if !have_graph && !failed {
                if !warmed {
                    self.tree_state.as_mut().unwrap().verify_graph_warmed.push(gkey);
                    screened_done = self.enqueue_verify_body(s, b, pos0, target_layer_ids, true, screen_in_body, roll_mode)?;
                    ran_graph = true;
                } else {
                    unsafe { rad_hip::hipStreamSynchronize(s) };
                    let mut cap_ok = false;
                    let mut cap_screened = false;
                    let cap = unsafe {
                        rad_hip::CapturedGraph::capture(|gs| {
                            if let Ok(sc_ok) = self.enqueue_verify_body(gs, b, pos0, target_layer_ids, true, screen_in_body, roll_mode) {
                                cap_ok = true;
                                cap_screened = sc_ok;
                            }
                        })
                    };
                    let st = self.tree_state.as_mut().unwrap();
                    if cap_ok && (!screen_in_body || cap_screened) {
                        if let Ok(g) = cap {
                            if st.verify_graphs.len() >= 160 { st.verify_graphs.remove(0); }
                            st.verify_graphs.push((b, screen_in_body, roll_mode, target_layer_ids.to_vec(), g));
                        } else { st.verify_graph_failed.push(gkey); }
                    } else { st.verify_graph_failed.push(gkey); }
                }
            }
            if !ran_graph {
                if let Some((_, gsc, _, _, ref g)) = self.tree_state.as_ref().unwrap().verify_graphs.iter().find(|(gb, gsc, grm, gids, _)| *gb == b && *gsc == screen_in_body && *grm == roll_mode && gids.as_slice() == target_layer_ids) {
                    g.launch_on(s).map_err(rad_hip::HipFail)?;
                    ran_graph = true;
                    screened_done = *gsc;
                }
            }
        }
        if !ran_graph {
            screened_done = self.enqueue_verify_body(s, b, pos0, target_layer_ids, false, screen_in_body, roll_mode)?;
        }
        if !self.has_lm_head {
            unsafe { rad_hip::hipStreamSynchronize(s); }
            return Ok(vec![0i32; b]);
        }
        let vocab = self.cfg.vocab_size;
        let st = self.tree_state.as_ref().unwrap();
        let logits_ptr = st.d_tree_logits.ptr as *mut f32;
        if !screened_done && !self.try_screen_verify_sample(s, b, sample_cfg, st.d_out_toks.ptr as *mut i32) {
            if self.can_screen_lm_head(b) {
                if let Some(ref head) = self.lm_head {
                    let head_x_ptr = self.verify_head_x_ptr();
                    head.matmul(s, head_x_ptr, self.xq_buf.ptr, logits_ptr, b)?;
                }
            }
            unsafe {
                if let Some((temp, top_k, top_p, min_p, seed)) = sample_cfg {
                    if temp > 1e-5 {
                        ops_ext::rad_llm_sample_topk_topp(s, logits_ptr as *const f32, st.d_out_toks.ptr as *mut i32, vocab as i32, b as i32, temp, top_k, top_p, min_p, seed);
                    } else {
                        ops::rad_softcap_argmax_batch(s, logits_ptr, self.cfg.final_logit_softcap, vocab as i32, vocab as i32, st.d_out_toks.ptr as *mut i32, b as i32);
                    }
                } else {
                    ops::rad_softcap_argmax_batch(s, logits_ptr, self.cfg.final_logit_softcap, vocab as i32, vocab as i32, st.d_out_toks.ptr as *mut i32, b as i32);
                }
            }
        }
        let mut preds = vec![0i32; b];
        let used_pin_d2h = if !cfg!(target_os = "macos") && b <= 256 {
            if let Some(ref pin) = st.h_pin_multi {
                if pin.len >= 4624 + b * 4 {
                    unsafe {
                        let dst_h = (pin.ptr as *mut u8).add(4624);
                        let rc = rad_hip::hipMemcpyAsync(
                            dst_h as *mut core::ffi::c_void,
                            st.d_out_toks.ptr as *const core::ffi::c_void,
                            b * 4,
                            rad_hip::HIP_MEMCPY_DEVICE_TO_HOST,
                            s,
                        );
                        rad_hip::hipStreamSynchronize(s);
                        if rc == rad_hip::HIP_SUCCESS {
                            std::ptr::copy_nonoverlapping(dst_h as *const i32, preds.as_mut_ptr(), b);
                            true
                        } else {
                            false
                        }
                    }
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            false
        };
        if !used_pin_d2h {
            unsafe { rad_hip::hipStreamSynchronize(s); }
            let raw_p = unsafe { std::slice::from_raw_parts_mut(preds.as_mut_ptr() as *mut u8, b * 4) };
            dev_copy_to_host(&st.d_out_toks, raw_p)?;
        }
        Ok(preds)
    }

    pub fn verify_ubtree_dev_tree_sampled(
        &mut self,
        d_tree_pack: *const i32,
        b: usize,
        is_tree: bool,
        target_layer_ids: &[usize],
        sample_cfg: Option<(f32, i32, f32, f32, u64)>,
    ) -> Result<(Vec<i32>, Vec<i32>, Vec<i32>, Vec<u64>, Vec<i32>)> {
        self.seq0_clean = false;
        if b < 2 || b > 32 || b > self.max_batch {
            anyhow::bail!("invalid dev tree size {b}");
        }
        if self.pos + b > self.max_ctx {
            anyhow::bail!("tree verify exceeds max_ctx");
        }
        if self.ple.is_some() || self.host_embd.is_some() {
            anyhow::bail!("dev tree verify requires GPU embeddings without PLE");
        }
        let has_shortconv = self.layers.iter().any(|l| matches!(l.attn, StdAttn::ShortConv(_)));
        if has_shortconv {
            anyhow::bail!("dev tree verify unsupported with ShortConv");
        }
        let is_linear_chain = !is_tree;
        let has_gdn = self.layers.iter().any(|l| matches!(l.attn, StdAttn::Gdn(_)));
        let all_gdn_roll = has_gdn
            && self.layers.iter().all(|l| match &l.attn {
                StdAttn::Gdn(g) => g.head_dim == 128 && g.d_conv == 4,
                _ => true,
            });
        let can_roll_b1 = all_gdn_roll
            && std::env::var("RAD_GDN_B1_ROLL").map(|v| v != "0").unwrap_or(true);
        self.ensure_tree_state(b)?;
        let owned_taps: Vec<usize> = if target_layer_ids.is_empty() && !self.anchor_tap_layers.is_empty() {
            self.anchor_tap_layers.clone()
        } else {
            Vec::new()
        };
        let target_layer_ids: &[usize] = if !owned_taps.is_empty() {
            &owned_taps
        } else {
            target_layer_ids
        };
        let pos0 = self.pos;
        let s = self.stream;
        let n_embd = self.cfg.n_embd;
        let n_cap = target_layer_ids.len();
        if can_roll_b1 {
            self.ensure_gdn_saved_alt()?;
            let pend_ok = self.tree_state.as_ref().and_then(|st| st.gdn_pending.as_ref()).map(|p| p.seqs.len() == 1 && p.seqs[0] == 0).unwrap_or(false);
            if !pend_ok { self.flush_pending_multi_gdn_commit(); }
        } else {
            self.flush_pending_multi_gdn_commit();
        }
        let (roll_mode, use_tree_roll) = {
            let st = self.tree_state.as_mut().unwrap();
            let need_cap_bytes = st.max_nodes * n_cap * n_embd * 4;
            if st.d_cap_feats.as_ref().map(|buf| buf.len < need_cap_bytes).unwrap_or(true) || st.cap_n_layers < n_cap {
                st.d_cap_feats = Some(dev_alloc(need_cap_bytes.max(16))?);
                st.cap_n_layers = n_cap;
                st.verify_graphs.clear();
                st.verify_graph_warmed.clear();
                st.multi_verify_graphs.clear();
                st.multi_verify_warmed.clear();
            }
            st.cap_b = b;
            st.last_pos0 = pos0;
            st.last_b1_roll = can_roll_b1 && !st.gdn_saved_alt.is_empty();
            unsafe {
                ops::rad_dstreamer_pack_verify_meta(
                    s,
                    d_tree_pack,
                    st.d_verify_meta.ptr as *mut i32,
                    pos0 as i32,
                    b as i32,
                    if is_tree { 1 } else { 0 },
                );
            }
            if st.last_b1_roll {
                let mut tail = [0i32; 66];
                let (po, pa, p_path) = if let Some(p) = st.gdn_pending.take() {
                    (p.offsets[0] as i32, p.acc_lens[0] as i32, p.path)
                } else {
                    (0i32, 0i32, None)
                };
                let prev_has_tree = p_path.is_some();
                if let Some(ref pv) = p_path {
                    let plen = pv.len().min(64);
                    for k in 0..plen {
                        tail[k] = pv[k];
                    }
                } else {
                    let plen = (pa.max(0) as usize).min(64);
                    for k in 0..plen {
                        tail[k] = k as i32;
                    }
                }
                tail[64] = po;
                tail[65] = pa;
                let dst_dev = unsafe { (st.d_verify_meta.ptr as *mut u8).add(384 * 4) as *mut core::ffi::c_void };
                let copied_pin = if let Some(ref pin) = st.h_pin_multi {
                    if pin.len >= 2048 + 66 * 4 {
                        unsafe {
                            let dst_h = (pin.ptr as *mut u8).add(2048);
                            std::ptr::copy_nonoverlapping(tail.as_ptr() as *const u8, dst_h, 66 * 4);
                            rad_hip::hipMemcpyAsync(dst_dev, dst_h as *const core::ffi::c_void, 66 * 4, rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, s) == rad_hip::HIP_SUCCESS
                        }
                    } else {
                        false
                    }
                } else {
                    false
                };
                if !copied_pin {
                    unsafe {
                        let rc = rad_hip::hipMemcpyAsync(dst_dev, tail.as_ptr() as *const core::ffi::c_void, 66 * 4, rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, s);
                        if rc != rad_hip::HIP_SUCCESS {
                            anyhow::bail!("dev tree verify gdn tail h2d failed rc={rc}");
                        }
                    }
                }
                (1 + st.gdn_cur_bank, !is_linear_chain || prev_has_tree)
            } else {
                (0, false)
            }
        };
        let all_moe_gpu = self.layers.iter().all(|l| !matches!(l.ffn, StdFfn::Moe(_)));
        let screen_in_body = sample_cfg.is_none() && self.can_screen_lm_head(b);
        let can_graph = !cfg!(target_os = "macos")
            && self.tp_world <= 1
            && all_moe_gpu
            && std::env::var("RAD_STD_NO_GRAPH").map(|v| v != "1").unwrap_or(true);
        let short_qsa = self.qsa.as_ref().map(|q| pos0 + b <= q.top_k_blocks * q.kpool).unwrap_or(false);
        let dec_tk = crate::arch::standard::DECODE_MOE_TOPK.load(std::sync::atomic::Ordering::Relaxed);
        let roll_mode = roll_mode | if short_qsa { 4 } else { 0 } | 8 | if use_tree_roll { 16 } else { 0 } | if is_linear_chain { 32 } else { 0 } | (dec_tk << 8);
        let mut ran_graph = false;
        let mut screened_done = false;
        if can_graph {
            let gkey = (b, screen_in_body, roll_mode);
            let have_graph = self.tree_state.as_ref().map(|st| {
                st.verify_graphs.iter().any(|(gb, gsc, grm, gids, _)| *gb == b && *gsc == screen_in_body && *grm == roll_mode && gids.as_slice() == target_layer_ids)
            }).unwrap_or(false);
            let failed = self.tree_state.as_ref().map(|st| st.verify_graph_failed.contains(&gkey)).unwrap_or(false);
            let warmed = self.tree_state.as_ref().map(|st| st.verify_graph_warmed.contains(&gkey)).unwrap_or(false);
            if !have_graph && !failed {
                if !warmed {
                    self.tree_state.as_mut().unwrap().verify_graph_warmed.push(gkey);
                    screened_done = self.enqueue_verify_body(s, b, pos0, target_layer_ids, true, screen_in_body, roll_mode)?;
                    ran_graph = true;
                } else {
                    unsafe { rad_hip::hipStreamSynchronize(s) };
                    let mut cap_ok = false;
                    let mut cap_screened = false;
                    let cap = unsafe {
                        rad_hip::CapturedGraph::capture(|gs| {
                            if let Ok(sc_ok) = self.enqueue_verify_body(gs, b, pos0, target_layer_ids, true, screen_in_body, roll_mode) {
                                cap_ok = true;
                                cap_screened = sc_ok;
                            }
                        })
                    };
                    let st = self.tree_state.as_mut().unwrap();
                    if cap_ok && (!screen_in_body || cap_screened) {
                        if let Ok(g) = cap {
                            if st.verify_graphs.len() >= 160 { st.verify_graphs.remove(0); }
                            st.verify_graphs.push((b, screen_in_body, roll_mode, target_layer_ids.to_vec(), g));
                        } else { st.verify_graph_failed.push(gkey); }
                    } else { st.verify_graph_failed.push(gkey); }
                }
            }
            if !ran_graph {
                if let Some((_, gsc, _, _, ref g)) = self.tree_state.as_ref().unwrap().verify_graphs.iter().find(|(gb, gsc, grm, gids, _)| *gb == b && *gsc == screen_in_body && *grm == roll_mode && gids.as_slice() == target_layer_ids) {
                    g.launch_on(s).map_err(rad_hip::HipFail)?;
                    ran_graph = true;
                    screened_done = *gsc;
                }
            }
        }
        if !ran_graph {
            screened_done = self.enqueue_verify_body(s, b, pos0, target_layer_ids, false, screen_in_body, roll_mode)?;
        }
        if self.has_lm_head {
            let vocab = self.cfg.vocab_size;
            let st = self.tree_state.as_ref().unwrap();
            let logits_ptr = st.d_tree_logits.ptr as *mut f32;
            if !screened_done && !self.try_screen_verify_sample(s, b, sample_cfg, st.d_out_toks.ptr as *mut i32) {
                if self.can_screen_lm_head(b) {
                    if let Some(ref head) = self.lm_head {
                        let head_x_ptr = self.verify_head_x_ptr();
                        head.matmul(s, head_x_ptr, self.xq_buf.ptr, logits_ptr, b)?;
                    }
                }
                unsafe {
                    if let Some((temp, top_k, top_p, min_p, seed)) = sample_cfg {
                        if temp > 1e-5 {
                            ops_ext::rad_llm_sample_topk_topp(s, logits_ptr as *const f32, st.d_out_toks.ptr as *mut i32, vocab as i32, b as i32, temp, top_k, top_p, min_p, seed);
                        } else {
                            ops::rad_softcap_argmax_batch(s, logits_ptr, self.cfg.final_logit_softcap, vocab as i32, vocab as i32, st.d_out_toks.ptr as *mut i32, b as i32);
                        }
                    } else {
                        ops::rad_softcap_argmax_batch(s, logits_ptr, self.cfg.final_logit_softcap, vocab as i32, vocab as i32, st.d_out_toks.ptr as *mut i32, b as i32);
                    }
                }
            }
        }
        let mut pack = [0u8; 528];
        let mut preds = vec![0i32; b];
        let st = self.tree_state.as_mut().unwrap();
        let used_pin = if !cfg!(target_os = "macos") {
            if let Some(ref pin) = st.h_pin_multi {
                if pin.len >= 4624 + b * 4 {
                    unsafe {
                        let h_pack = (pin.ptr as *mut u8).add(4096);
                        let h_pred = (pin.ptr as *mut u8).add(4624);
                        let r0 = rad_hip::hipMemcpyAsync(
                            h_pack as *mut core::ffi::c_void,
                            d_tree_pack as *const core::ffi::c_void,
                            528,
                            rad_hip::HIP_MEMCPY_DEVICE_TO_HOST,
                            s,
                        );
                        let r1 = if self.has_lm_head {
                            rad_hip::hipMemcpyAsync(
                                h_pred as *mut core::ffi::c_void,
                                st.d_out_toks.ptr as *const core::ffi::c_void,
                                b * 4,
                                rad_hip::HIP_MEMCPY_DEVICE_TO_HOST,
                                s,
                            )
                        } else {
                            rad_hip::HIP_SUCCESS
                        };
                        rad_hip::hipStreamSynchronize(s);
                        if r0 == rad_hip::HIP_SUCCESS && r1 == rad_hip::HIP_SUCCESS {
                            std::ptr::copy_nonoverlapping(h_pack, pack.as_mut_ptr(), 528);
                            if self.has_lm_head {
                                std::ptr::copy_nonoverlapping(h_pred as *const i32, preds.as_mut_ptr(), b);
                            }
                            true
                        } else {
                            false
                        }
                    }
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            false
        };
        if !used_pin {
            unsafe {
                rad_hip::hipStreamSynchronize(s);
                let r0 = rad_hip::hipMemcpy(
                    pack.as_mut_ptr() as *mut core::ffi::c_void,
                    d_tree_pack as *const core::ffi::c_void,
                    528,
                    rad_hip::HIP_MEMCPY_DEVICE_TO_HOST,
                );
                if r0 != rad_hip::HIP_SUCCESS {
                    anyhow::bail!("dev tree verify pack d2h failed rc={r0}");
                }
            }
            if self.has_lm_head {
                let raw_p = unsafe { std::slice::from_raw_parts_mut(preds.as_mut_ptr() as *mut u8, b * 4) };
                dev_copy_to_host(&st.d_out_toks, raw_p)?;
            }
        }
        let tokens = unsafe { std::slice::from_raw_parts(pack.as_ptr().add(16) as *const i32, b).to_vec() };
        let (parents, depths, anc) = if is_tree {
            let parents = unsafe { std::slice::from_raw_parts(pack.as_ptr().add(144) as *const i32, b).to_vec() };
            let depths = unsafe { std::slice::from_raw_parts(pack.as_ptr().add(272) as *const i32, b).to_vec() };
            let anc: Vec<u64> = unsafe { std::slice::from_raw_parts(pack.as_ptr().add(400) as *const u32, b) }
                .iter()
                .map(|&m| m as u64)
                .collect();
            (parents, depths, anc)
        } else {
            let parents: Vec<i32> = (0..b).map(|i| i as i32 - 1).collect();
            let depths: Vec<i32> = (0..b).map(|i| i as i32).collect();
            let anc: Vec<u64> = (0..b).map(|i| (1u64 << (i + 1)) - 1).collect();
            (parents, depths, anc)
        };
        st.last_tree_tokens.clear();
        st.last_tree_tokens.extend_from_slice(&tokens);
        Ok((tokens, parents, depths, anc, preds))
    }

    fn enqueue_verify_body(
        &self,
        s: rad_hip::HipStream,
        b: usize,
        pos0: usize,
        target_layer_ids: &[usize],
        use_dpos: bool,
        screen_greedy: bool,
        roll_mode: usize,
    ) -> Result<bool> {
        #[cfg(target_os = "macos")]
        let l0_all_hot = (roll_mode & 64) != 0;
        let is_linear_chain = (roll_mode & 32) != 0;
        let use_tree_roll = (roll_mode & 16) != 0;
        let use_packed_t = (roll_mode & 8) != 0;
        let short_qsa = (roll_mode & 4) != 0;
        let roll_mode = roll_mode & 3;
        let _bf16_guard = if b >= 64 { Some(crate::arch::standard_multi_spec::Bf16SuppressGuard::enter()) } else { None };
        let n_embd = self.cfg.n_embd;
        let n_embd_i = n_embd as i32;
        let st_v = self.tree_state.as_ref().unwrap();
        let d_cap_ptr = st_v.d_cap_feats.as_ref().unwrap().ptr as *mut f32;
        let (d_toks_p, d_pos_p, d_kv_pos_p, d_parent_ptr, d_anc_ptr, d_prev_path_p, d_prev_offs_p, d_prev_accs_p) = if use_packed_t {
            let vm = st_v.d_verify_meta.ptr as *const i32;
            let stride = if b <= 64 { 64usize } else { 128usize };
            unsafe {
                (
                    vm,
                    vm.add(stride),
                    vm.add(stride * 2),
                    vm.add(stride * 3),
                    vm.add(stride * 4) as *const u64,
                    vm.add(stride * 6),
                    vm.add(stride * 7),
                    vm.add(stride * 7 + 1),
                )
            }
        } else {
            (
                self.d_toks.ptr as *const i32,
                self.d_pos.ptr as *const i32,
                self.d_kv_pos.ptr as *const i32,
                st_v.d_parent.ptr as *const i32,
                st_v.d_anc.ptr as *const u64,
                std::ptr::null(),
                st_v.d_prev_offs.ptr as *const i32,
                st_v.d_prev_accs.ptr as *const i32,
            )
        };
        let tree_ssm_ptr = st_v
            .tree_ssm
            .as_ref()
            .map(|x| x.ptr as *mut f32)
            .unwrap_or(std::ptr::null_mut());

        self.embed_tokens_into_dev_on(s, d_toks_p, self.cur.ptr as *mut f32, b)?;
        unsafe {
            if self.inv_embd {
                if let Some(ref h) = self.hadamard {
                    ops_ext::rad_llm_fwht(
                        s,
                        self.cur.ptr as *const f32,
                        h.signs_ptr(self.cfg.n_embd),
                        self.cur.ptr as *mut f32,
                        n_embd_i,
                        b as i32,
                        h.block_size as i32,
                        h.inv_mode(),
                        0,
                        0,
                        0,
                    );
                }
            }
        }

        let neox = if self.cfg.rope_neox { 1 } else { 0 };
        let act_i = self.cfg.act_kind as i32;
        let can_fuse_q8 = n_embd <= 8192 && (n_embd & 31) == 0 && self.hc.is_none();
        if let Some(ref hc) = self.hc {
            hc.init_from_embd(s, &self.cur, b)?;
        }
        let mut has_pending_res = false;
        let mut pending_post_ffn: *const f32 = std::ptr::null();

        let mut hc_next_norm_done = false;
        let use_block_input_tap = self.use_hc_block_input_tap();
        for li in 0..self.layers.len() {
            if let Some(ref hc) = self.hc {
                if let Some(ref ple) = self.ple {
                    ple.apply_tree(s, li, &hc.streams, self.xq_buf.ptr, d_parent_ptr, b, self.cfg.rms_eps)?;
                }
            }
            let kv_idx = if self.kv.len() == 1 { 0 } else { li };
            let is_swa = self.cfg.layer_is_swa.get(li).copied().unwrap_or(false);
            let layer_swa = if is_swa { self.cfg.swa_window as i32 } else { 0 };
            let no_rope = self.cfg.layer_no_rope.get(li).copied().unwrap_or(false);
            let layer_rope_dim = if no_rope {
                0
            } else if !is_swa && self.cfg.rope_full_head_split {
                self.cfg.rope_dim_full as i32
            } else {
                self.cfg.rope_dim as i32
            };
            let layer_neox = if !is_swa && self.cfg.rope_full_head_split { 2 } else { neox };
            let layer_theta = if is_swa { self.cfg.rope_theta_local } else { self.cfg.rope_theta };

            let layer = &self.layers[li];
            let attn_rot_in = match &layer.attn {
                StdAttn::ShortConv(sc) => sc.rot_in,
                StdAttn::Gqa(gqa) => gqa.rot_in,
                StdAttn::Gdn(gdn) => gdn.rot_in,
                StdAttn::Mla(_) | StdAttn::Dsv41(_) => false,
            };
            let attn_needs_q8 = match &layer.attn {
                StdAttn::ShortConv(sc) => matches!(sc.in_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0),
                StdAttn::Gqa(gqa) => matches!(gqa.wq.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) || self.qsa.is_some(),
                StdAttn::Gdn(gdn) => matches!(gdn.wqkv.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0),
                _ => true,
            };
            let attn_direct_fp8 = !cfg!(target_os = "macos")
                && b >= 65
                && Self::swa_ring_supported()
                && self.hc.is_none()
                && self.qsa.is_none()
                && !attn_rot_in
                && (n_embd & 63) == 0
                && matches!(&layer.attn, StdAttn::Gqa(gqa) if gqa.wq.fmt == LinearFormat::Q4_0
                    && gqa.wk.fmt == LinearFormat::Q4_0
                    && gqa.wv.fmt == LinearFormat::Q4_0
                    && gqa.wq.lora.is_empty()
                    && gqa.wk.lora.is_empty()
                    && gqa.wv.lora.is_empty()
                    && gqa.attn_gate.as_ref().map_or(true, |ag| ag.fmt == LinearFormat::Q4_0 && ag.lora.is_empty()));
            let attn_fuse_q8 = if attn_needs_q8 && !attn_rot_in && can_fuse_q8 && !attn_direct_fp8 { 1 } else { 0 };
            let delta_ptr = if has_pending_res { self.proj_out.ptr as *const f32 } else { std::ptr::null() };
            let post_ptr = if has_pending_res { pending_post_ffn } else { std::ptr::null() };
            #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
            let mut attn_rot_done = false;
            #[cfg(target_os = "macos")]
            if b <= 32 && attn_rot_in && attn_fuse_q8 == 0 && (n_embd & 1023) == 0 && n_embd <= 8192 {
                if let Some(ref h) = self.hadamard {
                    if h.block_size == 1024 && !h.signs_after {
                        let wn = if matches!(layer.attn, StdAttn::Gdn(_)) { 1 } else { 0 };
                        unsafe {
                            ops_ext::rad_llm_post_res_rmsnorm_fwht(
                                s,
                                self.cur.ptr as *mut f32,
                                delta_ptr,
                                post_ptr,
                                layer.attn_norm.ptr as *const f32,
                                h.signs_ptr(self.cfg.n_embd),
                                self.norm_buf.ptr as *mut f32,
                                self.rot_buf.ptr as *mut f32,
                                n_embd_i,
                                b as i32,
                                self.cfg.rms_eps,
                                self.cfg.norm_weight_offset,
                                wn,
                            );
                        }
                        attn_rot_done = true;
                    }
                }
            }
            let mut hc_attn_q8_ready = false;
            #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
            let mut l0_table_hit = false;
            #[cfg(target_os = "macos")]
            if li == 0
                && l0_all_hot
                && !use_packed_t
                && b <= 64
                && !target_layer_ids.contains(&0)
                && self.ple.as_ref().map_or(true, |p| p.layer_slot_idx(0).is_none())
            {
                if let (Some(ref hc), StdAttn::Gdn(gdn)) = (&self.hc, &layer.attn) {
                    if let Some((ref tbl, _vocab)) = &hc.l0_table {
                        let cur_bank = if roll_mode > 0 { roll_mode - 1 } else { 0 };
                        let gs_ptrs = self.tree_state.as_ref().and_then(|st| {
                            let cur_vec = if cur_bank == 1 && !st.gdn_saved_alt.is_empty() { &st.gdn_saved_alt } else { &st.gdn_saved };
                            cur_vec.iter().find(|x| x.layer_idx == li).map(|gs| {
                                (gs.qkv_raw.ptr as *mut f32, gs.alpha.ptr as *mut f32, gs.beta.ptr as *mut f32)
                            })
                        });
                        let (qkv_raw_ptr, alpha_ptr, beta_ptr) = gs_ptrs.unwrap_or((
                            self.bcx_buf.ptr as *mut f32,
                            self.gdn_alpha_buf.ptr as *mut f32,
                            self.gdn_beta_buf.ptr as *mut f32,
                        ));
                        let rc = unsafe {
                            crate::arch::q4hc::rad_mtl_qwen4_l0_gather_f16(
                                s,
                                tbl.ptr,
                                d_toks_p,
                                qkv_raw_ptr,
                                self.gdn_z_buf.ptr as *mut f32,
                                alpha_ptr,
                                beta_ptr,
                                hc.inject_g_buf.ptr as *mut f32,
                                gdn.wqkv.n_out as i32,
                                gdn.wgate.n_out as i32,
                                gdn.walpha.n_out as i32,
                                gdn.wbeta.n_out as i32,
                                hc.hc_mult as i32,
                                b as i32,
                            )
                        };
                        if rc == 0 {
                            l0_table_hit = true;
                            hc_attn_q8_ready = true;
                        }
                    }
                }
            }
            if l0_table_hit {
            } else if let Some(ref hc) = self.hc {
                if hc_next_norm_done {
                    hc_attn_q8_ready = hc.pre_sublayer_from_normed(s, li, false, &self.norm_buf, self.xq_buf.ptr, b, attn_needs_q8 && !attn_rot_in)?;
                    hc_next_norm_done = false;
                } else {
                    hc_attn_q8_ready = hc.pre_sublayer(s, li, false, &self.norm_buf, self.xq_buf.ptr, b, self.cfg.rms_eps, self.cfg.norm_weight_offset, attn_needs_q8 && !attn_rot_in)?;
                }
                if use_block_input_tap {
                    if let Some(ci) = target_layer_ids.iter().position(|&lid| lid + 1 == li) {
                        unsafe {
                            let dst = d_cap_ptr.add(ci * b * n_embd);
                            if ops_ext::rad_llm_cap_gather_f32(s, self.norm_buf.ptr as *const f32, dst, std::ptr::null(), 1, n_embd_i, -1, b as i32) != 0 {
                                rad_hip::hipMemcpyAsync(dst as *mut core::ffi::c_void, self.norm_buf.ptr, b * n_embd * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                            }
                        }
                    }
                }
            } else if !attn_rot_done {
                let attn_norm_flags = if attn_direct_fp8 { 4 | 8 } else { attn_fuse_q8 };
                unsafe {
                    ops_ext::rad_llm_post_res_rmsnorm_q8(
                        s,
                        self.cur.ptr as *mut f32,
                        delta_ptr,
                        post_ptr,
                        layer.attn_norm.ptr as *const f32,
                        self.norm_buf.ptr as *mut f32,
                        self.xq_buf.ptr,
                        n_embd_i,
                        b as i32,
                        self.cfg.rms_eps,
                        self.cfg.norm_weight_offset,
                        attn_norm_flags | self.post_norm_flag(),
                    );
                }
            }
            let attn_x_ptr = if attn_rot_done {
                self.rot_buf.ptr as *const f32
            } else if attn_rot_in {
                if let Some(ref h) = self.hadamard {
                    unsafe {
                        ops_ext::rad_llm_fwht(
                            s,
                            self.norm_buf.ptr as *const f32,
                            h.signs_ptr(self.cfg.n_embd),
                            self.rot_buf.ptr as *mut f32,
                            n_embd_i,
                            b as i32,
                            h.block_size as i32,
                            h.fwd_mode(),
                            0,
                            0,
                            0,
                        );
                    }
                    self.rot_buf.ptr as *const f32
                } else {
                    self.norm_buf.ptr as *const f32
                }
            } else {
                self.norm_buf.ptr as *const f32
            };
            if attn_needs_q8 && attn_fuse_q8 == 0 && !hc_attn_q8_ready && !attn_direct_fp8 {
                unsafe {
                    ops::rad_quantize_q8_1(s, attn_x_ptr, self.xq_buf.ptr, n_embd_i, b as i32);
                }
            }
            has_pending_res = false;
            pending_post_ffn = std::ptr::null();

            match &layer.attn {
                StdAttn::ShortConv(sc) => {
                    let st = self.tree_state.as_ref().unwrap();
                    let scs = st
                        .sc_saved
                        .iter()
                        .find(|x| x.layer_idx == li)
                        .ok_or_else(|| anyhow::anyhow!("missing shortconv saved state"))?;
                    let st_ptr = self.conv_states[li]
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("missing conv state"))?
                        .ptr as *mut f32;
                    let st_bytes = (sc.l_cache.saturating_sub(1)).max(1) * scs.sc_dim * 4;
                    unsafe {
                        rad_hip::hipMemcpyAsync(
                            scs.saved_state.ptr,
                            st_ptr as *const core::ffi::c_void,
                            st_bytes,
                            rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                            s,
                        );
                    }
                    sc.in_proj.matmul_prequant(s, self.xq_buf.ptr, attn_x_ptr, scs.bcx_saved.ptr as *mut f32, b)?;
                    unsafe {
                        ops_ext::rad_llm_lfm_shortconv(
                            s,
                            scs.bcx_saved.ptr as *const f32,
                            sc.conv_w.ptr as *const f32,
                            st_ptr,
                            self.attn_out.ptr as *mut f32,
                            self.xq_buf.ptr,
                            scs.sc_dim as i32,
                            sc.l_cache as i32,
                            b as i32,
                            0,
                        );
                    }
                    let sc_out_in = if sc.rot_o {
                        if let Some(ref h) = self.hadamard {
                            unsafe {
                                ops_ext::rad_llm_fwht(
                                    s,
                                    self.attn_out.ptr as *const f32,
                                    h.signs_ptr(sc.out_proj.n_in),
                                    self.rot_buf.ptr as *mut f32,
                                    sc.out_proj.n_in as i32,
                                    b as i32,
                                    h.block_size as i32,
                                    h.fwd_mode(),
                                    0,
                                    0,
                                    0,
                                );
                            }
                            self.rot_buf.ptr as *const f32
                        } else {
                            self.attn_out.ptr as *const f32
                        }
                    } else {
                        self.attn_out.ptr as *const f32
                    };
                    sc.out_proj.matmul(s, sc_out_in, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                }
                StdAttn::Gdn(gdn) => {
                    let cur_bank = if roll_mode > 0 { roll_mode - 1 } else { 0 };
                    let gs_ptrs = self.tree_state.as_ref().and_then(|st| {
                        let cur_vec = if cur_bank == 1 && !st.gdn_saved_alt.is_empty() { &st.gdn_saved_alt } else { &st.gdn_saved };
                        cur_vec.iter().find(|x| x.layer_idx == li).map(|gs| {
                            (gs.qkv_raw.ptr as *mut f32, gs.qkv_conv.ptr as *mut f32, gs.alpha.ptr as *mut f32, gs.beta.ptr as *mut f32)
                        })
                    });
                    let (qkv_raw_ptr, qkv_conv_ptr, alpha_ptr, beta_ptr) = gs_ptrs.unwrap_or((
                        self.bcx_buf.ptr as *mut f32,
                        self.gdn_qkv_conv_buf.ptr as *mut f32,
                        self.gdn_alpha_buf.ptr as *mut f32,
                        self.gdn_beta_buf.ptr as *mut f32,
                    ));
                    if !l0_table_hit {
                    #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
                    let mut gdn_in4_done = false;
                    #[cfg(target_os = "macos")]
                    if b >= 1
                        && b <= 64
                        && !gdn.rot_in
                        && gdn.wqkv.fmt == LinearFormat::Q4_0
                        && gdn.wgate.fmt == LinearFormat::Q4_0
                        && gdn.walpha.fmt == LinearFormat::F32
                        && gdn.wbeta.fmt == LinearFormat::F32
                        && gdn.wqkv.bias.is_none()
                        && gdn.wgate.bias.is_none()
                        && gdn.walpha.bias.is_none()
                        && gdn.wbeta.bias.is_none()
                        && gdn.wqkv.n_in == gdn.walpha.n_in
                    {
                        gdn_in4_done = unsafe {
                            crate::arch::q4hc::rad_mtl_gdn_in4_q4_f16(
                                s,
                                gdn.wqkv.w.ptr as *const u8,
                                gdn.wgate.w.ptr as *const u8,
                                gdn.walpha.w.ptr as *const f32,
                                gdn.wbeta.w.ptr as *const f32,
                                self.xq_buf.ptr,
                                self.norm_buf.ptr as *const f32,
                                qkv_raw_ptr,
                                self.gdn_z_buf.ptr as *mut f32,
                                alpha_ptr,
                                beta_ptr,
                                gdn.wqkv.n_out as i32,
                                gdn.wgate.n_out as i32,
                                gdn.walpha.n_out as i32,
                                gdn.wbeta.n_out as i32,
                                gdn.wqkv.n_in as i32,
                                b as i32,
                            ) == 0
                        };
                    }
                    if !gdn_in4_done {
                    let max_pair_b = 128;
                    let mut gdn_pair_done = false;
                    if b >= 1 && b <= max_pair_b && matches!(gdn.wqkv.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && gdn.wqkv.fmt == gdn.wgate.fmt && gdn.wqkv.bias.is_none() && gdn.wgate.bias.is_none() {
                        let k_arg = if gdn.wqkv.fmt == LinearFormat::Q8_0 { -(gdn.wqkv.n_in as i32) } else { gdn.wqkv.n_in as i32 };
                        gdn_pair_done = unsafe { ops_ext::rad_llm_pair_q4_b14(s, gdn.wqkv.w.ptr as *const u8, gdn.wgate.w.ptr as *const u8, self.xq_buf.ptr, qkv_raw_ptr, self.gdn_z_buf.ptr as *mut f32, gdn.wqkv.n_out as i32, gdn.wgate.n_out as i32, k_arg, b as i32) == 0 };
                    }
                    if !gdn_pair_done {
                        gdn.wqkv.matmul_prequant(s, self.xq_buf.ptr, attn_x_ptr, qkv_raw_ptr, b)?;
                        gdn.wgate.matmul_prequant(s, self.xq_buf.ptr, attn_x_ptr, self.gdn_z_buf.ptr as *mut f32, b)?;
                    }
                    let max_ab_b = 128;
                    let mut ab_done = false;
                    if b >= 2 && b <= max_ab_b && gdn.walpha.fmt == LinearFormat::F32 && gdn.wbeta.fmt == LinearFormat::F32 && gdn.walpha.bias.is_none() && gdn.wbeta.bias.is_none() {
                        ab_done = unsafe {
                            ops_ext::rad_llm_gemv_f16_pair_b4(s, gdn.walpha.w.ptr as *const f32, gdn.wbeta.w.ptr as *const f32, self.norm_buf.ptr as *const f32, alpha_ptr, beta_ptr, gdn.walpha.n_out as i32, gdn.wbeta.n_out as i32, gdn.walpha.n_in as i32, b as i32) == 0
                        };
                    }
                    if !ab_done {
                        gdn.walpha.matmul(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, alpha_ptr, b)?;
                        gdn.wbeta.matmul(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, beta_ptr, b)?;
                    }
                    }
                    }
                    let conv_dim = (gdn.n_k_heads * gdn.head_dim * 2 + gdn.n_v_heads * gdn.head_dim) as i32;
                    let c_st_m = self.conv_states[li].as_ref().ok_or_else(|| anyhow::anyhow!("missing gdn conv state"))?.ptr as *mut f32;
                    let s_st_m = self.gdn_ssm_states[li].as_ref().ok_or_else(|| anyhow::anyhow!("missing gdn ssm state"))?.ptr as *mut f32;
                    let gdn_eps = if self.cfg.arch_name.contains("qwen4") { -self.cfg.rms_eps } else { self.cfg.rms_eps };
                    let nk_arg = if gdn.v_grouped { -(gdn.n_k_heads as i32) } else { gdn.n_k_heads as i32 };
                    let mut rolled = false;
                    let mut gdn_wo_q8_ready = false;
                    let want_gdn_q8 = (!cfg!(target_os = "macos") || b >= 2) && !gdn.rot_o && gdn.head_dim == 128 && matches!(gdn.wo.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
                    if roll_mode > 0 {
                        if let Some(st_ref) = self.tree_state.as_ref() {
                            let prev_vec = if cur_bank == 1 { &st_ref.gdn_saved } else { &st_ref.gdn_saved_alt };
                            if let Some(gp) = prev_vec.iter().find(|x| x.layer_idx == li) {
                                if use_tree_roll {
                                    if want_gdn_q8 {
                                        rolled = unsafe {
                                            ops_ext::rad_llm_gdn_recur_tree_roll(
                                                s, gp.qkv_raw.ptr as *const f32, gp.qkv_conv.ptr as *const f32,
                                                gp.alpha.ptr as *const f32, gp.beta.ptr as *const f32,
                                                d_prev_path_p, d_prev_accs_p,
                                                qkv_raw_ptr as *const f32, gdn.conv_w.ptr as *const f32, qkv_conv_ptr,
                                                self.gdn_z_buf.ptr as *const f32, alpha_ptr as *const f32, beta_ptr as *const f32,
                                                gdn.ssm_a.ptr as *const f32, gdn.ssm_dt.ptr as *const f32, gdn.ssm_norm.ptr as *const f32,
                                                c_st_m, s_st_m, tree_ssm_ptr, d_parent_ptr,
                                                self.xq_buf.ptr as *mut f32, conv_dim, gdn.d_conv as i32,
                                                nk_arg, gdn.n_v_heads as i32, -(gdn.head_dim as i32), b as i32, gdn_eps,
                                            ) == 0
                                        };
                                        if rolled {
                                            gdn_wo_q8_ready = true;
                                        }
                                    }
                                    if !rolled {
                                        rolled = unsafe {
                                            ops_ext::rad_llm_gdn_recur_tree_roll(
                                                s, gp.qkv_raw.ptr as *const f32, gp.qkv_conv.ptr as *const f32,
                                                gp.alpha.ptr as *const f32, gp.beta.ptr as *const f32,
                                                d_prev_path_p, d_prev_accs_p,
                                                qkv_raw_ptr as *const f32, gdn.conv_w.ptr as *const f32, qkv_conv_ptr,
                                                self.gdn_z_buf.ptr as *const f32, alpha_ptr as *const f32, beta_ptr as *const f32,
                                                gdn.ssm_a.ptr as *const f32, gdn.ssm_dt.ptr as *const f32, gdn.ssm_norm.ptr as *const f32,
                                                c_st_m, s_st_m, tree_ssm_ptr, d_parent_ptr,
                                                self.attn_out.ptr as *mut f32, conv_dim, gdn.d_conv as i32,
                                                nk_arg, gdn.n_v_heads as i32, gdn.head_dim as i32, b as i32, gdn_eps,
                                            ) == 0
                                        };
                                    }
                                } else {
                                    let (c_p, s_p, offs, lens) = ([c_st_m], [s_st_m], [0i32], [b as i32]);
                                    if want_gdn_q8 {
                                        rolled = unsafe {
                                            ops_ext::rad_llm_gdn_recur_chain_multi_roll(
                                                s, gp.qkv_raw.ptr as *const f32, gp.qkv_conv.ptr as *const f32,
                                                gp.alpha.ptr as *const f32, gp.beta.ptr as *const f32,
                                                d_prev_offs_p, d_prev_accs_p,
                                                qkv_raw_ptr as *const f32, gdn.conv_w.ptr as *const f32, qkv_conv_ptr,
                                                self.gdn_z_buf.ptr as *const f32, alpha_ptr as *const f32, beta_ptr as *const f32,
                                                gdn.ssm_a.ptr as *const f32, gdn.ssm_dt.ptr as *const f32, gdn.ssm_norm.ptr as *const f32,
                                                c_p.as_ptr(), s_p.as_ptr(), offs.as_ptr(), lens.as_ptr(),
                                                self.xq_buf.ptr as *mut f32, conv_dim, gdn.d_conv as i32,
                                                nk_arg, gdn.n_v_heads as i32, -(gdn.head_dim as i32), 1, gdn_eps,
                                            ) == 0
                                        };
                                        if rolled {
                                            gdn_wo_q8_ready = true;
                                        }
                                    }
                                    if !rolled {
                                        rolled = unsafe {
                                            ops_ext::rad_llm_gdn_recur_chain_multi_roll(
                                                s, gp.qkv_raw.ptr as *const f32, gp.qkv_conv.ptr as *const f32,
                                                gp.alpha.ptr as *const f32, gp.beta.ptr as *const f32,
                                                d_prev_offs_p, d_prev_accs_p,
                                                qkv_raw_ptr as *const f32, gdn.conv_w.ptr as *const f32, qkv_conv_ptr,
                                                self.gdn_z_buf.ptr as *const f32, alpha_ptr as *const f32, beta_ptr as *const f32,
                                                gdn.ssm_a.ptr as *const f32, gdn.ssm_dt.ptr as *const f32, gdn.ssm_norm.ptr as *const f32,
                                                c_p.as_ptr(), s_p.as_ptr(), offs.as_ptr(), lens.as_ptr(),
                                                self.attn_out.ptr as *mut f32, conv_dim, gdn.d_conv as i32,
                                                nk_arg, gdn.n_v_heads as i32, gdn.head_dim as i32, 1, gdn_eps,
                                            ) == 0
                                        };
                                    }
                                }
                            }
                        }
                    }
                    if !rolled {
                        unsafe {
                            ops_ext::rad_llm_gdn_conv_silu_tree(s, qkv_raw_ptr as *const f32, gdn.conv_w.ptr as *const f32, c_st_m as *const f32, d_parent_ptr, qkv_conv_ptr, conv_dim, gdn.d_conv as i32, b as i32);
                            if want_gdn_q8 && ops_ext::rad_llm_gdn_recur_tree(s, qkv_conv_ptr as *const f32, self.gdn_z_buf.ptr as *const f32, alpha_ptr as *const f32, beta_ptr as *const f32, gdn.ssm_a.ptr as *const f32, gdn.ssm_dt.ptr as *const f32, gdn.ssm_norm.ptr as *const f32, s_st_m as *const f32, tree_ssm_ptr, d_parent_ptr, self.xq_buf.ptr as *mut f32, nk_arg, gdn.n_v_heads as i32, -(gdn.head_dim as i32), b as i32, gdn_eps) == 0 {
                                gdn_wo_q8_ready = true;
                            } else {
                                ops_ext::rad_llm_gdn_recur_tree(s, qkv_conv_ptr as *const f32, self.gdn_z_buf.ptr as *const f32, alpha_ptr as *const f32, beta_ptr as *const f32, gdn.ssm_a.ptr as *const f32, gdn.ssm_dt.ptr as *const f32, gdn.ssm_norm.ptr as *const f32, s_st_m as *const f32, tree_ssm_ptr, d_parent_ptr, self.attn_out.ptr as *mut f32, nk_arg, gdn.n_v_heads as i32, gdn.head_dim as i32, b as i32, gdn_eps);
                            }
                        }
                    }
                    if gdn_wo_q8_ready {
                        gdn.wo.matmul_prequant(s, self.xq_buf.ptr, self.attn_out.ptr as *const f32, self.proj_out.ptr as *mut f32, b)?;
                    } else {
                        let wo_in = if gdn.rot_o {
                            if let Some(ref h) = self.hadamard {
                                let rep = if h.gdn_v_grouped { gdn.n_v_heads / gdn.n_k_heads.max(1) } else { 1 };
                                unsafe {
                                    ops_ext::rad_llm_fwht(
                                        s,
                                        self.attn_out.ptr as *const f32,
                                        h.signs_ptr(gdn.wo.n_in),
                                        self.rot_buf.ptr as *mut f32,
                                        gdn.wo.n_in as i32,
                                        b as i32,
                                        h.block_size as i32,
                                        h.fwd_mode(),
                                        gdn.head_dim as i32,
                                        gdn.n_k_heads as i32,
                                        rep as i32,
                                    );
                                }
                                self.rot_buf.ptr as *const f32
                            } else {
                                self.attn_out.ptr as *const f32
                            }
                        } else {
                            self.attn_out.ptr as *const f32
                        };
                        gdn.wo.matmul(s, wo_in, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                    }
                }
                StdAttn::Gqa(gqa) => {
                    let q_proj_dst = if gqa.q_has_gate {
                        self.q_full_buf.ptr as *mut f32
                    } else {
                        self.q_buf.ptr as *mut f32
                    };
                    let max_qkv_b = if cfg!(target_os = "macos") { 128 } else { 64 };
                    let min_qkv_b = if gqa.wq.fmt == LinearFormat::Q8_0 { 1 } else { 2 };
                    let mut qkv_done = false;
                    let mut attn_gate_done = false;
                    if !gqa.q_has_gate
                        && b >= 2
                        && b <= max_qkv_b
                        && gqa.wq.fmt == LinearFormat::Q4_0
                        && gqa.wk.fmt == LinearFormat::Q4_0
                        && gqa.wv.fmt == LinearFormat::Q4_0
                        && gqa.wq.bias.is_none()
                        && gqa.wk.bias.is_none()
                        && gqa.wv.bias.is_none()
                    {
                        if let Some(ref ag) = gqa.attn_gate {
                            if ag.fmt == LinearFormat::Q4_0 && ag.bias.is_none() && ag.n_in == gqa.wq.n_in {
                                #[cfg(target_os = "macos")]
                                {
                                    attn_gate_done = unsafe {
                                        ops_ext::rad_llm_qkvg_q4_b4(
                                            s,
                                            gqa.wq.w.ptr as *const u8,
                                            gqa.wk.w.ptr as *const u8,
                                            gqa.wv.w.ptr as *const u8,
                                            ag.w.ptr as *const u8,
                                            self.xq_buf.ptr,
                                            q_proj_dst,
                                            self.k_buf.ptr as *mut f32,
                                            self.v_buf.ptr as *mut f32,
                                            self.head_gate_buf.ptr as *mut f32,
                                            gqa.wq.n_out as i32,
                                            gqa.wk.n_out as i32,
                                            ag.n_out as i32,
                                            gqa.wq.n_in as i32,
                                            b as i32,
                                        ) == 0
                                    };
                                }
                                #[cfg(not(target_os = "macos"))]
                                {
                                    attn_gate_done = unsafe {
                                        call_rocm_qkvg_q4_b4(
                                            s,
                                            gqa.wq.w.ptr as *const u8,
                                            gqa.wk.w.ptr as *const u8,
                                            gqa.wv.w.ptr as *const u8,
                                            ag.w.ptr as *const u8,
                                            self.xq_buf.ptr,
                                            q_proj_dst,
                                            self.k_buf.ptr as *mut f32,
                                            self.v_buf.ptr as *mut f32,
                                            self.head_gate_buf.ptr as *mut f32,
                                            gqa.wq.n_out as i32,
                                            gqa.wk.n_out as i32,
                                            ag.n_out as i32,
                                            gqa.wq.n_in as i32,
                                            b as i32,
                                        ) == 0
                                    };
                                }
                                if attn_gate_done {
                                    qkv_done = true;
                                }
                            }
                        }
                    }
                    if !qkv_done && b >= min_qkv_b && b <= max_qkv_b && matches!(gqa.wq.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && gqa.wq.fmt == gqa.wk.fmt && gqa.wq.fmt == gqa.wv.fmt && gqa.wq.bias.is_none() && gqa.wk.bias.is_none() && gqa.wv.bias.is_none() {
                        let k_arg = if gqa.wq.fmt == LinearFormat::Q8_0 { -(gqa.wq.n_in as i32) } else { gqa.wq.n_in as i32 };
                        qkv_done = unsafe { ops_ext::rad_llm_qkv_q4_b4(s, gqa.wq.w.ptr as *const u8, gqa.wk.w.ptr as *const u8, gqa.wv.w.ptr as *const u8, self.xq_buf.ptr, q_proj_dst, self.k_buf.ptr as *mut f32, self.v_buf.ptr as *mut f32, gqa.wq.n_out as i32, gqa.wk.n_out as i32, k_arg, b as i32) == 0 };
                    }
                    if !qkv_done {
                        if !cfg!(target_os = "macos")
                            && super::standard::use_gqa_f32_direct_q4_matmul(
                                b,
                                hc_attn_q8_ready,
                                Self::swa_ring_supported(),
                                gqa.wq.fmt == LinearFormat::Q4_0
                                    && gqa.wk.fmt == LinearFormat::Q4_0
                                    && gqa.wv.fmt == LinearFormat::Q4_0,
                            )
                        {
                            gqa.wq.matmul(s, attn_x_ptr, self.xq_buf.ptr, q_proj_dst, b)?;
                            gqa.wk.matmul(s, attn_x_ptr, self.xq_buf.ptr, self.k_buf.ptr as *mut f32, b)?;
                            gqa.wv.matmul(s, attn_x_ptr, self.xq_buf.ptr, self.v_buf.ptr as *mut f32, b)?;
                        } else {
                            gqa.wq.matmul_prequant(s, self.xq_buf.ptr, attn_x_ptr, q_proj_dst, b)?;
                            gqa.wk.matmul_prequant(s, self.xq_buf.ptr, attn_x_ptr, self.k_buf.ptr as *mut f32, b)?;
                            gqa.wv.matmul_prequant(s, self.xq_buf.ptr, attn_x_ptr, self.v_buf.ptr as *mut f32, b)?;
                        }
                    }
                    if gqa.q_has_gate {
                        unsafe {
                            ops_ext::rad_llm_q_gate_split(
                                s,
                                self.q_full_buf.ptr as *const f32,
                                self.q_buf.ptr as *mut f32,
                                self.head_gate_buf.ptr as *mut f32,
                                self.cfg.n_head as i32,
                                self.cfg.head_dim as i32,
                                b as i32,
                            );
                        }
                    } else if !attn_gate_done {
                        if let Some(ref ag) = gqa.attn_gate {
                            if !cfg!(target_os = "macos")
                                && super::standard::use_gqa_f32_direct_q4_matmul(
                                    b,
                                    hc_attn_q8_ready,
                                    Self::swa_ring_supported(),
                                    !gqa.rot_in && ag.fmt == LinearFormat::Q4_0,
                                )
                            {
                                ag.matmul(s, attn_x_ptr, self.xq_buf.ptr, self.head_gate_buf.ptr as *mut f32, b)?;
                            } else {
                                ag.matmul_prequant(s, self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.head_gate_buf.ptr as *mut f32, b)?;
                            }
                        }
                    }
                    let qn_ptr = layer.q_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                    let kn_ptr = layer.k_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                    let qsa_tree_ready = if layer_swa == 0 {
                        if let Some(ref qsa) = self.qsa {
                            let d_p0 = if use_dpos { d_kv_pos_p } else { std::ptr::null() };
                            if b > 64 {
                                if short_qsa {
                                    qsa.run_prep_k_only(s, li, kv_idx, self.xq_buf.ptr, attn_x_ptr, d_pos_p, d_kv_pos_p, b, layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset)?;
                                    false
                                } else {
                                    qsa.run_prep_and_select(s, li, kv_idx, self.xq_buf.ptr, attn_x_ptr, d_pos_p, d_kv_pos_p, std::ptr::null(), pos0 as i32, b, layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset, false)?
                                }
                            } else {
                                qsa.run_verify_step(s, li, kv_idx, self.xq_buf.ptr, attn_x_ptr, d_pos_p, d_kv_pos_p, d_p0, pos0 as i32, b, layer_rope_dim, layer_theta, self.cfg.rms_eps, layer_neox, self.cfg.norm_weight_offset, short_qsa)?
                            }
                        } else { false }
                    } else { false };
                    let gqa_max_ctx = if short_qsa { self.qsa.as_ref().map(|q| (q.top_k_blocks * q.kpool).min(self.max_ctx)).unwrap_or(self.max_ctx) } else { self.max_ctx };
                    let d_p0_tree = if use_dpos { d_kv_pos_p } else { std::ptr::null() };
                    unsafe {
                        let use_tq = self.kv_tq_bits > 0;
                        ops_ext::rad_llm_qk_norm_rope_kv(
                            s,
                            self.q_buf.ptr as *mut f32,
                            self.k_buf.ptr as *mut f32,
                            self.v_buf.ptr as *const f32,
                            qn_ptr,
                            kn_ptr,
                            self.kv[kv_idx].k.ptr as *mut u16,
                            self.kv[kv_idx].v.ptr as *mut u16,
                            d_pos_p,
                            d_kv_pos_p,
                            b as i32,
                            self.cfg.n_head as i32,
                            self.cfg.n_head_kv as i32,
                            self.cfg.head_dim as i32,
                            layer_rope_dim,
                            self.max_ctx as i32,
                            layer_theta,
                            self.cfg.rms_eps,
                            layer_neox,
                            self.cfg.norm_weight_offset,
                            if use_tq { 0 } else { 1 },
                        );
                        if use_tq {
                            ops_ext::rad_llm_tq_store_kv(
                                s,
                                self.k_buf.ptr as *const f32,
                                self.v_buf.ptr as *const f32,
                                self.kv[kv_idx].k.ptr as *mut u32,
                                self.kv[kv_idx].v.ptr as *mut u32,
                                d_kv_pos_p,
                                b as i32,
                                self.cfg.n_head_kv as i32,
                                self.cfg.head_dim as i32,
                                self.kv_tq_bits,
                            );
                            if qsa_tree_ready && self.qsa.as_ref().map(|qsa| qsa.run_sparse_tq(s, self.q_buf.ptr as *const f32, self.kv[kv_idx].k.ptr as *const u32, self.kv[kv_idx].v.ptr as *const u32, d_anc_ptr, self.attn_out.ptr as *mut f32, d_p0_tree, pos0 as i32, b, self.cfg.n_head as i32, self.cfg.n_head_kv as i32, self.cfg.head_dim as i32, self.cfg.attn_logit_softcap, self.kv_tq_bits, true)).unwrap_or(false) {
                            } else if use_dpos {
                                ops_ext::rad_llm_gqa_batch_tq_dpos(
                                    s,
                                    self.q_buf.ptr as *const f32,
                                    self.kv[kv_idx].k.ptr as *const u32,
                                    self.kv[kv_idx].v.ptr as *const u32,
                                    d_anc_ptr,
                                    self.attn_out.ptr as *mut f32,
                                    d_kv_pos_p,
                                    b as i32,
                                    self.cfg.n_head as i32,
                                    self.cfg.n_head_kv as i32,
                                    self.cfg.head_dim as i32,
                                    layer_swa,
                                    self.cfg.attn_logit_softcap,
                                    self.kv_tq_bits,
                                    if is_linear_chain { 0 } else { 1 },
                                );
                            } else {
                                ops_ext::rad_llm_gqa_batch_tq(
                                    s,
                                    self.q_buf.ptr as *const f32,
                                    self.kv[kv_idx].k.ptr as *const u32,
                                    self.kv[kv_idx].v.ptr as *const u32,
                                    d_anc_ptr,
                                    self.attn_out.ptr as *mut f32,
                                    pos0 as i32,
                                    b as i32,
                                    self.cfg.n_head as i32,
                                    self.cfg.n_head_kv as i32,
                                    self.cfg.head_dim as i32,
                                    layer_swa,
                                    self.cfg.attn_logit_softcap,
                                    self.kv_tq_bits,
                                    if is_linear_chain || b > 64 { 0 } else { 1 },
                                );
                            }
                        } else if b > 64 {
                            ops_ext::rad_llm_qsa_kmx_invalidate(self.kv[kv_idx].k.ptr);
                            ops_ext::rad_llm_qsa_kmx_invalidate(self.kv[kv_idx].v.ptr);
                            if qsa_tree_ready && self.qsa.as_ref().map(|qsa| qsa.run_sparse_f16_ctx(s, self.q_buf.ptr as *const f32, self.kv[kv_idx].k.ptr as *const u16, self.kv[kv_idx].v.ptr as *const u16, std::ptr::null(), self.attn_out.ptr as *mut f32, std::ptr::null(), pos0 as i32, b, self.cfg.n_head as i32, self.cfg.n_head_kv as i32, self.cfg.head_dim as i32, self.max_ctx, self.cfg.attn_logit_softcap, false)).unwrap_or(false) {
                            } else {
                                ops_ext::rad_llm_gqa_prefill(
                                    s,
                                    self.q_buf.ptr as *const f32,
                                    self.kv[kv_idx].k.ptr as *const u16,
                                    self.kv[kv_idx].v.ptr as *const u16,
                                    std::ptr::null(),
                                    self.attn_out.ptr as *mut f32,
                                    pos0 as i32,
                                    b as i32,
                                    self.cfg.n_head as i32,
                                    self.cfg.n_head_kv as i32,
                                    self.cfg.head_dim as i32,
                                    self.max_ctx as i32,
                                    layer_swa,
                                    self.cfg.attn_logit_softcap,
                                    0,
                                );
                            }
                        } else if qsa_tree_ready && self.qsa.as_ref().map(|qsa| qsa.run_sparse_f16_ctx(s, self.q_buf.ptr as *const f32, self.kv[kv_idx].k.ptr as *const u16, self.kv[kv_idx].v.ptr as *const u16, d_anc_ptr, self.attn_out.ptr as *mut f32, d_p0_tree, pos0 as i32, b, self.cfg.n_head as i32, self.cfg.n_head_kv as i32, self.cfg.head_dim as i32, self.max_ctx, self.cfg.attn_logit_softcap, true)).unwrap_or(false) {
                        } else if is_swa && self.swa_ring_cap() > 0 && self.swa_ring_cap() < self.max_ctx {
                            let kc_one = [self.kv[kv_idx].k.ptr as *const u16];
                            let vc_one = [self.kv[kv_idx].v.ptr as *const u16];
                            let off_one = [0i32];
                            let len_one = [b as i32];
                            let p0_one = [pos0 as i32];
                            ops_ext::rad_llm_gqa_tree_dpos_multi(
                                s,
                                self.q_buf.ptr as *const f32,
                                kc_one.as_ptr(),
                                vc_one.as_ptr(),
                                off_one.as_ptr(),
                                len_one.as_ptr(),
                                p0_one.as_ptr(),
                                d_anc_ptr,
                                self.attn_out.ptr as *mut f32,
                                d_kv_pos_p,
                                1,
                                b as i32,
                                self.cfg.n_head as i32,
                                self.cfg.n_head_kv as i32,
                                self.cfg.head_dim as i32,
                                layer_swa,
                                self.cfg.attn_logit_softcap,
                                if use_dpos { 1 } else { 0 },
                            );
                        } else if use_dpos {
                            ops_ext::rad_llm_gqa_tree_dpos(
                                s,
                                self.q_buf.ptr as *const f32,
                                self.kv[kv_idx].k.ptr as *const u16,
                                self.kv[kv_idx].v.ptr as *const u16,
                                d_anc_ptr,
                                self.attn_out.ptr as *mut f32,
                                d_kv_pos_p,
                                b as i32,
                                self.cfg.n_head as i32,
                                self.cfg.n_head_kv as i32,
                                self.cfg.head_dim as i32,
                                gqa_max_ctx as i32,
                                layer_swa,
                                self.cfg.attn_logit_softcap,
                            );
                        } else {
                            ops_ext::rad_llm_gqa_tree(
                                s,
                                self.q_buf.ptr as *const f32,
                                self.kv[kv_idx].k.ptr as *const u16,
                                self.kv[kv_idx].v.ptr as *const u16,
                                d_anc_ptr,
                                self.attn_out.ptr as *mut f32,
                                pos0 as i32,
                                b as i32,
                                self.cfg.n_head as i32,
                                self.cfg.n_head_kv as i32,
                                self.cfg.head_dim as i32,
                                gqa_max_ctx as i32,
                                layer_swa,
                                self.cfg.attn_logit_softcap,
                            );
                        }
                        #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
                        let mut gqa_rot_fused = false;
                        let mut gqa_wo_q8_ready = false;
                        let q_stride_gqa = self.cfg.n_head * self.cfg.head_dim;
                        if gqa.q_has_gate {
                            #[cfg(target_os = "macos")]
                            if gqa.rot_o && (gqa.wo.n_in & 1023) == 0 && gqa.wo.n_in == q_stride_gqa {
                                if let Some(ref h) = self.hadamard {
                                    if h.block_size == 1024 && !h.signs_after {
                                        ops_ext::rad_llm_elem_gate_mul_fwht(
                                            s,
                                            self.attn_out.ptr as *const f32,
                                            self.head_gate_buf.ptr as *const f32,
                                            h.signs_ptr(gqa.wo.n_in),
                                            self.rot_buf.ptr as *mut f32,
                                            gqa.wo.n_in as i32,
                                            b as i32,
                                        );
                                        gqa_rot_fused = true;
                                    }
                                }
                            }
                            if !gqa_rot_fused {
                                if !cfg!(target_os = "macos") && b <= 64 && !gqa.rot_o && matches!(gqa.wo.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && (q_stride_gqa & 31) == 0 {
                                    let hg_mode = if gqa.wo.fmt == LinearFormat::Q4_0 && (q_stride_gqa & 63) == 0 { 3 } else { 2 };
                                    ops_ext::rad_llm_head_gate_mul(
                                        s,
                                        self.attn_out.ptr as *mut f32,
                                        self.head_gate_buf.ptr as *const f32,
                                        self.xq_buf.ptr,
                                        self.cfg.n_head as i32,
                                        self.cfg.head_dim as i32,
                                        b as i32,
                                        hg_mode,
                                    );
                                    gqa_wo_q8_ready = true;
                                } else {
                                    let gate_b = super::standard::gqa_elem_gate_batch_arg(
                                        cfg!(target_os = "macos"),
                                        b,
                                        gqa.rot_o,
                                        matches!(gqa.wo.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0),
                                        !gqa.wo.lora.is_empty(),
                                        q_stride_gqa,
                                    );
                                    ops_ext::rad_llm_elem_gate_mul(
                                        s,
                                        self.attn_out.ptr as *mut f32,
                                        self.head_gate_buf.ptr as *const f32,
                                        q_stride_gqa as i32,
                                        gate_b,
                                    );
                                }
                            }
                        } else if let Some(ref ag) = gqa.attn_gate {
                            if ag.n_out == self.cfg.n_head * self.cfg.head_dim {
                                #[cfg(target_os = "macos")]
                                if !gqa.rot_o && matches!(gqa.wo.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) {
                                    gqa_wo_q8_ready = ops_ext::rad_llm_elem_gate_mul_q8(
                                        s,
                                        self.attn_out.ptr as *const f32,
                                        self.head_gate_buf.ptr as *const f32,
                                        self.xq_buf.ptr,
                                        (self.cfg.n_head * self.cfg.head_dim) as i32,
                                        b as i32,
                                    ) == 0;
                                }
                                #[cfg(not(target_os = "macos"))]
                                if b <= 64 && !gqa.rot_o && matches!(gqa.wo.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && (q_stride_gqa & 31) == 0 {
                                    let hg_mode = if gqa.wo.fmt == LinearFormat::Q4_0 && (q_stride_gqa & 63) == 0 { 3 } else { 2 };
                                    ops_ext::rad_llm_head_gate_mul(
                                        s,
                                        self.attn_out.ptr as *mut f32,
                                        self.head_gate_buf.ptr as *const f32,
                                        self.xq_buf.ptr,
                                        self.cfg.n_head as i32,
                                        self.cfg.head_dim as i32,
                                        b as i32,
                                        hg_mode,
                                    );
                                    gqa_wo_q8_ready = true;
                                }
                                if !gqa_wo_q8_ready {
                                    let gate_b = super::standard::gqa_elem_gate_batch_arg(
                                        cfg!(target_os = "macos"),
                                        b,
                                        gqa.rot_o,
                                        matches!(gqa.wo.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0),
                                        !gqa.wo.lora.is_empty(),
                                        q_stride_gqa,
                                    );
                                    ops_ext::rad_llm_elem_gate_mul(
                                        s,
                                        self.attn_out.ptr as *mut f32,
                                        self.head_gate_buf.ptr as *const f32,
                                        (self.cfg.n_head * self.cfg.head_dim) as i32,
                                        gate_b,
                                    );
                                }
                            } else {
                                let hg_mode = if !cfg!(target_os = "macos") && b >= 65 && !gqa.rot_o && matches!(gqa.wo.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && (q_stride_gqa & 63) == 0 {
                                    4
                                } else {
                                    0
                                };
                                ops_ext::rad_llm_head_gate_mul(
                                    s,
                                    self.attn_out.ptr as *mut f32,
                                    self.head_gate_buf.ptr as *const f32,
                                    self.xq_buf.ptr,
                                    self.cfg.n_head as i32,
                                    self.cfg.head_dim as i32,
                                    b as i32,
                                    hg_mode,
                                );
                            }
                        }
                        if gqa_wo_q8_ready {
                            gqa.wo.matmul_prequant(s, self.xq_buf.ptr, self.attn_out.ptr as *const f32, self.proj_out.ptr as *mut f32, b)?;
                        } else if gqa_rot_fused {
                            gqa.wo.matmul(s, self.rot_buf.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                        } else if gqa.rot_o {
                            if let Some(ref h) = self.hadamard {
                                ops_ext::rad_llm_fwht(
                                    s,
                                    self.attn_out.ptr as *const f32,
                                    h.signs_ptr(gqa.wo.n_in),
                                    self.rot_buf.ptr as *mut f32,
                                    gqa.wo.n_in as i32,
                                    b as i32,
                                    h.block_size as i32,
                                    h.fwd_mode(),
                                    0,
                                    0,
                                    0,
                                );
                                gqa.wo.matmul(s, self.rot_buf.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                            } else {
                                gqa.wo.matmul(s, self.attn_out.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                            }
                        } else {
                            gqa.wo.matmul(s, self.attn_out.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                        }
                    }
                }
                _ => anyhow::bail!("verify_ubtree supports GQA, GDN, and ShortConv attention layers"),
            }

            let pan_ptr = layer.post_attn_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
            let ffn_needs_q8 = match &layer.ffn {
                StdFfn::Dense(mlp) => matches!(mlp.w_gate.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0),
                StdFfn::Moe(_) | StdFfn::MoeStacked(_) => false,
            };
            let ffn_rot_in = matches!(&layer.ffn, StdFfn::Dense(mlp) if mlp.rot_in);
            let ffn_direct_fp8 = !cfg!(target_os = "macos")
                && b >= 65
                && Self::swa_ring_supported()
                && self.hc.is_none()
                && !ffn_rot_in
                && act_i != 2
                && act_i != 4
                && (n_embd & 63) == 0
                && matches!(&layer.ffn, StdFfn::Dense(mlp) if !mlp.rot_down
                    && mlp.w_gate.fmt == LinearFormat::Q4_0
                    && mlp.w_up.fmt == LinearFormat::Q4_0
                    && mlp.w_gate.bias.is_none()
                    && mlp.w_up.bias.is_none()
                    && mlp.w_gate.lora.is_empty()
                    && mlp.w_up.lora.is_empty()
                    && (mlp.w_gate.n_out & 31) == 0
                    && (mlp.w_gate.n_in & 63) == 0);
            let ffn_fuse_q8 = if ffn_needs_q8 && !ffn_rot_in && can_fuse_q8 && !ffn_direct_fp8 { 1 } else { 0 };
            #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
            let mut ffn_rot_done = false;
            #[cfg(target_os = "macos")]
            if b <= 32 && ffn_rot_in && ffn_fuse_q8 == 0 && (n_embd & 1023) == 0 && n_embd <= 8192 {
                if let Some(ref h) = self.hadamard {
                    if h.block_size == 1024 && !h.signs_after {
                        unsafe {
                            ops_ext::rad_llm_post_res_rmsnorm_fwht(
                                s,
                                self.cur.ptr as *mut f32,
                                self.proj_out.ptr as *const f32,
                                pan_ptr,
                                layer.ffn_norm.ptr as *const f32,
                                h.signs_ptr(self.cfg.n_embd),
                                self.norm_buf.ptr as *mut f32,
                                self.rot_buf.ptr as *mut f32,
                                n_embd_i,
                                b as i32,
                                self.cfg.rms_eps,
                                self.cfg.norm_weight_offset,
                                0,
                            );
                        }
                        ffn_rot_done = true;
                    }
                }
            }
            let mut hc_ffn_q8_ready = false;
            if self.tp_world > 1 { self.maybe_tp_allreduce(s, self.proj_out.ptr as *mut f32, b * n_embd, (li * 2) as u32)?; }
            let want_ffn_q8 = ffn_needs_q8 || matches!(layer.ffn, StdFfn::MoeStacked(_));
            if let Some(ref hc) = self.hc {
                hc_ffn_q8_ready = hc.post_attn_pre_ffn(s, li, &self.proj_out, &self.norm_buf, self.xq_buf.ptr, b, self.cfg.rms_eps, self.cfg.norm_weight_offset, want_ffn_q8 && !ffn_rot_in)?;
            } else if !ffn_rot_done {
                let ffn_norm_flags = if ffn_direct_fp8 { 4 | 8 } else { ffn_fuse_q8 };
                unsafe {
                    ops_ext::rad_llm_post_res_rmsnorm_q8(
                        s,
                        self.cur.ptr as *mut f32,
                        self.proj_out.ptr as *const f32,
                        pan_ptr,
                        layer.ffn_norm.ptr as *const f32,
                        self.norm_buf.ptr as *mut f32,
                        self.xq_buf.ptr,
                        n_embd_i,
                        b as i32,
                        self.cfg.rms_eps,
                        self.cfg.norm_weight_offset,
                        ffn_norm_flags | self.post_norm_flag(),
                    );
                }
            }

            let mut hc_post_ffn_done = false;
            match &layer.ffn {
                StdFfn::Dense(mlp) => {
                    let ffn_x_ptr = if ffn_rot_done {
                        self.rot_buf.ptr as *const f32
                    } else if mlp.rot_in {
                        if let Some(ref h) = self.hadamard {
                            unsafe {
                                ops_ext::rad_llm_fwht(
                                    s,
                                    self.norm_buf.ptr as *const f32,
                                    h.signs_ptr(self.cfg.n_embd),
                                    self.rot_buf.ptr as *mut f32,
                                    n_embd_i,
                                    b as i32,
                                    h.block_size as i32,
                                    h.fwd_mode(),
                                    0,
                                    0,
                                    0,
                                );
                            }
                            self.rot_buf.ptr as *const f32
                        } else {
                            self.norm_buf.ptr as *const f32
                        }
                    } else {
                        self.norm_buf.ptr as *const f32
                    };
                    if ffn_needs_q8 && ffn_fuse_q8 == 0 && !ffn_direct_fp8 {
                        unsafe {
                            ops::rad_quantize_q8_1(s, ffn_x_ptr, self.xq_buf.ptr, n_embd_i, b as i32);
                        }
                    }
                    Self::run_dense_mlp_on(
                        s,
                        mlp,
                        self.hadamard.as_ref(),
                        self.xq_buf.ptr,
                        ffn_x_ptr,
                        self.rot_buf.ptr as *mut f32,
                        self.gate_buf.ptr as *mut f32,
                        self.up_buf.ptr as *mut f32,
                        self.act_buf.ptr as *mut f32,
                        self.xq_buf.ptr,
                        self.proj_out.ptr as *mut f32,
                        b,
                        act_i,
                    )?;
                }
                StdFfn::Moe(moe) => {
                    let n_exp = moe.experts.len();
                    moe.router.matmul(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, self.router_logits.ptr as *mut f32, b)?;
                    unsafe {
                        ops::rad_zero_f32(s, self.moe_accum.ptr as *mut f32, (b * n_embd) as i32);
                        rad_hip::hipStreamSynchronize(s);
                    }
                    let mut h_logits = vec![0.0f32; b * n_exp];
                    let raw = unsafe { std::slice::from_raw_parts_mut(h_logits.as_mut_ptr() as *mut u8, h_logits.len() * 4) };
                    dev_copy_to_host(&self.router_logits, raw)?;
                    for t in 0..b {
                        let sel = self.route_topk(&h_logits[t * n_exp..(t + 1) * n_exp], moe.router_bias.as_deref());
                        let x_tok = unsafe { (self.norm_buf.ptr as *const f32).add(t * n_embd) };
                        let dst_tok = unsafe { (self.moe_accum.ptr as *mut f32).add(t * n_embd) };
                        for (ei, wt) in sel {
                            let exp = &moe.experts[ei];
                            unsafe { ops::rad_quantize_q8_1(s, x_tok, self.xq_buf.ptr, n_embd_i, 1); }
                            Self::run_dense_mlp_on(
                                s, exp, self.hadamard.as_ref(), self.xq_buf.ptr, x_tok,
                                self.rot_buf.ptr as *mut f32, self.gate_buf.ptr as *mut f32, self.up_buf.ptr as *mut f32,
                                self.act_buf.ptr as *mut f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, 1, act_i,
                            )?;
                            unsafe { ops_ext::rad_llm_scale_add(s, dst_tok, self.proj_out.ptr as *const f32, wt, n_embd_i, 1); }
                        }
                    }
                    if let Some(ref sh) = moe.shared {
                        unsafe { ops::rad_quantize_q8_1(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, n_embd_i, b as i32); }
                        Self::run_dense_mlp_on(
                            s, sh, self.hadamard.as_ref(), self.xq_buf.ptr, self.norm_buf.ptr as *const f32,
                            self.rot_buf.ptr as *mut f32, self.gate_buf.ptr as *mut f32, self.up_buf.ptr as *mut f32,
                            self.act_buf.ptr as *mut f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b, act_i,
                        )?;
                        unsafe { ops_ext::rad_llm_res_add_batch(s, self.moe_accum.ptr as *mut f32, self.proj_out.ptr as *const f32, n_embd_i, b as i32); }
                    }
                    unsafe {
                        rad_hip::hipMemcpyAsync(self.proj_out.ptr, self.moe_accum.ptr, b * n_embd * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                    }
                }
                StdFfn::MoeStacked(moe) => {
                    let sc = self.stacked_moe_scratch.as_ref().ok_or_else(|| anyhow::anyhow!("missing stacked moe scratch"))?;
                    let dst_routed = if moe.shared.is_some() { &self.moe_accum } else { &self.proj_out };
                    let defer_moe_red = b >= 2
                        && moe.shared.is_some()
                        && moe.shared_gate.is_some()
                        && self.tp_world <= 1
                        && (n_embd & 3) == 0
                        && self.hc.as_ref().map_or(false, |h| h.hc_mult <= 4 && h.layers[li].ffn.fused_inject);
                    if defer_moe_red {
                        unsafe { ops_ext::rad_llm_moe_defer_reduce(self.moe_accum.ptr as *const f32, 1); }
                    }
                    let dec_tk = crate::arch::standard::DECODE_MOE_TOPK.load(std::sync::atomic::Ordering::Relaxed);
                    let topk_ov = if dec_tk > 0 { Some(dec_tk) } else { None };
                    let sh_fused = crate::arch::q4hc::run_stacked_moe_routed_with_shared(s, moe, sc, &self.cfg, &self.norm_buf, &self.xq_buf, &self.router_logits, dst_routed, &self.act_buf, &self.proj_out, b, act_i, hc_ffn_q8_ready, topk_ov)?;
                    if defer_moe_red {
                        unsafe { ops_ext::rad_llm_moe_defer_reduce(std::ptr::null(), 0); }
                    }
                    if let Some(ref sh) = moe.shared {
                        if !sh_fused {
                            Self::run_dense_mlp_on(
                                s, sh, self.hadamard.as_ref(), self.xq_buf.ptr, self.norm_buf.ptr as *const f32,
                                self.rot_buf.ptr as *mut f32, self.gate_buf.ptr as *mut f32, self.up_buf.ptr as *mut f32,
                                self.act_buf.ptr as *mut f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b, act_i,
                            )?;
                        }
                        if self.tp_world <= 1 { if let (Some(ref sg), Some(ref hc)) = (&moe.shared_gate, &self.hc) {
                            let can_fuse_next = li + 1 < self.layers.len() && (use_block_input_tap || !target_layer_ids.contains(&li)) && self.ple.as_ref().map_or(true, |p| p.layer_slot_idx(li + 1).is_none());
                            if can_fuse_next && hc.try_post_ffn_shared_moe_next_norm(s, li, &self.norm_buf, sg, &self.proj_out, &self.moe_accum, self.xq_buf.ptr, b, self.cfg.rms_eps) {
                                hc_post_ffn_done = true;
                                hc_next_norm_done = true;
                            } else if hc.try_post_ffn_shared_moe(s, li, &self.norm_buf, sg, &self.proj_out, &self.moe_accum, b) {
                                hc_post_ffn_done = true;
                            }
                        } }
                        if !hc_post_ffn_done {
                            if let Some(ref sg) = moe.shared_gate {
                                crate::arch::q4hc::apply_shared_expert_gate_dev(s, &self.norm_buf, sg, &self.proj_out, n_embd, b)?;
                            }
                            unsafe { ops_ext::rad_llm_res_add_batch(s, self.proj_out.ptr as *mut f32, self.moe_accum.ptr as *const f32, n_embd_i, b as i32); }
                        }
                    }
                }
            }

            if !hc_post_ffn_done && self.tp_world > 1 { self.maybe_tp_allreduce(s, self.proj_out.ptr as *mut f32, b * n_embd, (li * 2 + 1) as u32)?; }
            if let Some(ref hc) = self.hc {
                if !hc_post_ffn_done {
                    hc.post_sublayer(s, li, true, &self.proj_out, b)?;
                }
                if !use_block_input_tap {
                    if let Some(ci) = target_layer_ids.iter().position(|&lid| lid == li) {
                        hc.mean_collapse_to(s, unsafe { d_cap_ptr.add(ci * b * n_embd) }, b);
                    }
                }
            } else {
                let state_idx = li + 1;
                let cap_ci = target_layer_ids.iter().position(|&lid| lid + 1 == state_idx);
                if cap_ci.is_none() && li + 1 < self.layers.len() {
                    has_pending_res = true;
                    pending_post_ffn = layer.post_ffn_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                } else {
                    if let Some(ref pfn) = layer.post_ffn_norm {
                        unsafe {
                            ops_ext::rad_llm_rmsnorm(s, self.proj_out.ptr as *const f32, pfn.ptr as *const f32, self.proj_out.ptr as *mut f32, n_embd_i, b as i32, self.cfg.post_norm_eps, self.cfg.norm_weight_offset);
                        }
                    }
                    unsafe {
                        ops_ext::rad_llm_res_add_batch(s, self.cur.ptr as *mut f32, self.proj_out.ptr as *const f32, n_embd_i, b as i32);
                    }
                    if let Some(ci) = cap_ci {
                        unsafe {
                            let dst = d_cap_ptr.add(ci * b * n_embd) as *mut core::ffi::c_void;
                            rad_hip::hipMemcpyAsync(dst, self.cur.ptr, b * n_embd * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                        }
                    }
                }
            }
        }

        if !self.has_lm_head { return Ok(false); }
        let skip_out_norm = self.hc.as_ref().map(|h| h.out_norm.is_some()).unwrap_or(false);
        let head_needs_q8 = match &self.lm_head {
            Some(head) => matches!(head.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0),
            None => self.tok_embd_fmt == 8 || self.tok_embd_fmt == 2,
        };
        let mut hc_head_q8_ready = false;
        if let Some(ref hc) = self.hc {
            hc_head_q8_ready = hc.collapse_to_out(s, &self.cur, self.xq_buf.ptr, b, self.cfg.rms_eps, self.cfg.norm_weight_offset, skip_out_norm && head_needs_q8 && !self.rot_lm_head)?;
        }
        let head_fuse_q8 = if hc_head_q8_ready || (!skip_out_norm && head_needs_q8 && !self.rot_lm_head && can_fuse_q8) { 1 } else { 0 };
        let base_head_ptr = if skip_out_norm {
            self.cur.ptr as *const f32
        } else {
            unsafe { ops_ext::rad_llm_post_res_rmsnorm_q8(s, self.cur.ptr as *mut f32, std::ptr::null(), std::ptr::null(), self.out_norm.ptr as *const f32, self.norm_buf.ptr as *mut f32, self.xq_buf.ptr, n_embd_i, b as i32, self.cfg.rms_eps, self.cfg.norm_weight_offset, head_fuse_q8); }
            self.norm_buf.ptr as *const f32
        };
        let head_x_ptr = if self.rot_lm_head {
            if let Some(ref h) = self.hadamard {
                unsafe {
                    ops_ext::rad_llm_fwht(
                        s,
                        base_head_ptr,
                        h.signs_ptr(self.cfg.n_embd),
                        self.rot_buf.ptr as *mut f32,
                        n_embd_i,
                        b as i32,
                        h.block_size as i32,
                        h.fwd_mode(),
                        0,
                        0,
                        0,
                    );
                }
                self.rot_buf.ptr as *const f32
            } else {
                base_head_ptr
            }
        } else {
            base_head_ptr
        };
        let vocab = self.cfg.vocab_size;
        if self.can_screen_lm_head(b) {
            if head_fuse_q8 == 0 && !cfg!(target_os = "macos") {
                unsafe { ops::rad_quantize_q8_1(s, head_x_ptr, self.xq_buf.ptr, n_embd_i, b as i32); }
            }
            if screen_greedy {
                let d_out = self.tree_state.as_ref().unwrap().d_out_toks.ptr as *mut i32;
                return Ok(self.try_screen_verify_sample(s, b, None, d_out));
            }
            return Ok(false);
        }
        let logits_ptr = self.tree_state.as_ref().unwrap().d_tree_logits.ptr as *mut f32;
        if let Some(ref head) = self.lm_head {
            if head_fuse_q8 != 0 {
                head.matmul_prequant(s, self.xq_buf.ptr, head_x_ptr, logits_ptr, b)?;
            } else {
                head.matmul(s, head_x_ptr, self.xq_buf.ptr, logits_ptr, b)?;
            }
        } else {
            match self.tok_embd_fmt {
                41 => unsafe {
                    ops_ext::rad_llm_gemm_q1_0(s, self.tok_embd.ptr as *const u8, head_x_ptr, logits_ptr, vocab as i32, n_embd_i, b as i32);
                },
                42 => unsafe {
                    ops_ext::rad_llm_gemm_q2_0(s, self.tok_embd.ptr as *const u8, head_x_ptr, logits_ptr, vocab as i32, n_embd_i, b as i32);
                },
                8 => unsafe {
                    if head_fuse_q8 == 0 {
                        ops::rad_quantize_q8_1(s, head_x_ptr, self.xq_buf.ptr, n_embd_i, b as i32);
                    }
                    ops::rad_gemm_q8_0_sudot4(s, self.tok_embd.ptr as *const u8, self.xq_buf.ptr, logits_ptr, vocab as i32, n_embd_i, b as i32);
                },
                2 => unsafe {
                    if head_fuse_q8 == 0 {
                        ops::rad_quantize_q8_1(s, head_x_ptr, self.xq_buf.ptr, n_embd_i, b as i32);
                    }
                    ops::rad_gemm_q4_0_sudot4(s, self.tok_embd.ptr as *const u8, self.xq_buf.ptr, logits_ptr, vocab as i32, n_embd_i, b as i32);
                },
                30 => unsafe {
                    ops::rad_gemm_bf16(s, self.tok_embd.ptr as *const u16, head_x_ptr, logits_ptr, vocab as i32, n_embd_i, b as i32);
                },
                _ => unsafe {
                    ops::rad_gemm_f32(s, self.tok_embd.ptr as *const f32, head_x_ptr, logits_ptr, vocab as i32, n_embd_i, b as i32);
                },
            }
        }
        Ok(false)
    }

    pub fn gather_tree_cap_feats_to_dev(
        &self,
        path: &[i32],
        dst_f32: *mut f32,
        n_cap: usize,
        stream: rad_hip::HipStream,
    ) -> Result<()> {
        let st = self.tree_state.as_ref().ok_or_else(|| anyhow::anyhow!("missing tree state"))?;
        let cap_buf = st.d_cap_feats.as_ref().ok_or_else(|| anyhow::anyhow!("missing d_cap_feats"))?;
        let b = st.cap_b;
        let n_embd = self.cfg.n_embd;
        let base_src = cap_buf.ptr as *const f32;
        if !path.is_empty() && (n_embd & 3) == 0 {
            let mut all_ok = true;
            let mut off = 0usize;
            while off < path.len() {
                let take = (path.len() - off).min(64);
                let rc = unsafe {
                    ops_ext::rad_llm_cap_gather_f32(
                        stream,
                        base_src,
                        dst_f32.add(off * n_cap * n_embd),
                        path.as_ptr().add(off),
                        b as i32,
                        n_embd as i32,
                        n_cap as i32,
                        take as i32,
                    )
                };
                if rc != 0 {
                    all_ok = false;
                    break;
                }
                off += take;
            }
            if all_ok {
                return Ok(());
            }
        }
        let row_bytes = n_embd * 4;
        for (i, &nid) in path.iter().enumerate() {
            let t = nid as usize;
            let dst_tok = i * n_cap * n_embd;
            for ci in 0..n_cap {
                unsafe {
                    let src = base_src.add((ci * b + t) * n_embd) as *const core::ffi::c_void;
                    let dst = dst_f32.add(dst_tok + ci * n_embd) as *mut core::ffi::c_void;
                    rad_hip::hipMemcpyAsync(dst, src, row_bytes, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, stream);
                }
            }
        }
        Ok(())
    }

    pub fn stream_handle(&self) -> rad_hip::HipStream {
        self.stream
    }

    pub fn seq_anchor_hidden_ptr(&self, seq: usize) -> Result<*const f32> {
        if seq == 0 {
            Ok(self.d_anchor_h.ptr as *const f32)
        } else {
            let m = self.multi.as_ref().ok_or_else(|| anyhow::anyhow!("multi slots not allocated"))?;
            let slot = m.extra.get(seq - 1).ok_or_else(|| anyhow::anyhow!("invalid seq {seq}"))?;
            Ok(slot.d_anchor_h.ptr as *const f32)
        }
    }

    pub fn set_anchor_tap_layers(&mut self, layers: &[usize]) -> Result<()> {
        if self.anchor_tap_layers.as_slice() == layers && (layers.is_empty() || self.d_anchor_taps.is_some()) {
            return Ok(());
        }
        for &li in layers {
            if li + 1 >= self.layers.len() {
                anyhow::bail!("anchor tap layer {li} out of range (n_layers={})", self.layers.len());
            }
        }
        self.anchor_tap_layers = layers.to_vec();
        if layers.is_empty() {
            self.d_anchor_taps = None;
            if let Some(ref mut m) = self.multi {
                for slot in &mut m.extra {
                    slot.d_anchor_taps = None;
                }
            }
            return Ok(());
        }
        let bytes = layers.len() * self.cfg.n_embd * 4;
        self.d_anchor_taps = Some(dev_alloc(bytes)?);
        if let Some(ref mut m) = self.multi {
            for slot in &mut m.extra {
                slot.d_anchor_taps = Some(dev_alloc(bytes)?);
            }
        }
        Ok(())
    }

    pub fn seq_anchor_taps_ptr(&self, seq: usize) -> Result<*const f32> {
        if seq == 0 {
            self.d_anchor_taps
                .as_ref()
                .map(|b| b.ptr as *const f32)
                .ok_or_else(|| anyhow::anyhow!("anchor taps not configured"))
        } else {
            let m = self.multi.as_ref().ok_or_else(|| anyhow::anyhow!("multi slots not allocated"))?;
            let slot = m.extra.get(seq - 1).ok_or_else(|| anyhow::anyhow!("invalid seq {seq}"))?;
            slot.d_anchor_taps
                .as_ref()
                .map(|b| b.ptr as *const f32)
                .ok_or_else(|| anyhow::anyhow!("slot anchor taps not configured"))
        }
    }

    pub fn last_hidden_dev_ptr(&self) -> *const f32 {
        if let Some(ref hc) = self.hc {
            hc.streams.ptr as *const f32
        } else {
            self.cur.ptr as *const f32
        }
    }

    pub fn kv_layer_indices(&self) -> Vec<usize> {
        self.layers
            .iter()
            .enumerate()
            .filter_map(|(li, l)| match l.attn {
                StdAttn::Gqa(_) => Some(li),
                _ => None,
            })
            .collect()
    }

    pub fn target_kv_view(&self, seq: usize, layer_idx: usize) -> Result<TargetKvView> {
        if layer_idx >= self.layers.len() {
            anyhow::bail!("dstreamer target layer_idx {layer_idx} >= {}", self.layers.len());
        }
        if !matches!(self.layers[layer_idx].attn, StdAttn::Gqa(_)) {
            anyhow::bail!("dstreamer target layer {layer_idx} does not have a GQA KV cache");
        }
        let kv_idx = if self.kv.len() == 1 { 0 } else { layer_idx };
        let (k_ptr, v_ptr, kv_len, max_ctx) = if seq == 0 {
            (
                self.kv[kv_idx].k.ptr as *const core::ffi::c_void,
                self.kv[kv_idx].v.ptr as *const core::ffi::c_void,
                self.pos,
                self.max_ctx,
            )
        } else {
            let m = self.multi.as_ref().ok_or_else(|| anyhow::anyhow!("multi state not enabled for seq {seq}"))?;
            let slot = m.extra.get(seq - 1).ok_or_else(|| anyhow::anyhow!("invalid seq {seq}"))?;
            (
                slot.kv[kv_idx].k.ptr as *const core::ffi::c_void,
                slot.kv[kv_idx].v.ptr as *const core::ffi::c_void,
                slot.pos,
                slot.max_ctx,
            )
        };
        let global_li = self.layer_offset + layer_idx;
        let max_ctx = self.layer_kv_cap(global_li, max_ctx);
        let is_swa = self.cfg.layer_is_swa.get(global_li).copied().unwrap_or(false);
        let swa_window = if is_swa { self.cfg.swa_window as i32 } else { 0 };
        let no_rope = self.cfg.layer_no_rope.get(global_li).copied().unwrap_or(false);
        let rope_dim = if no_rope {
            0
        } else if !is_swa && self.cfg.rope_full_head_split {
            self.cfg.rope_dim_full as i32
        } else {
            self.cfg.rope_dim as i32
        };
        let neox = if self.cfg.rope_neox { 1 } else { 0 };
        let rope_neox = if !is_swa && self.cfg.rope_full_head_split { 2 } else { neox };
        let rope_theta = if is_swa { self.cfg.rope_theta_local } else { self.cfg.rope_theta };
        Ok(TargetKvView {
            k_ptr,
            v_ptr,
            kv_len,
            max_ctx,
            kv_tq_bits: self.kv_tq_bits,
            rope_dim,
            rope_neox,
            rope_theta,
            swa_window,
        })
    }

    pub fn build_q4_draft_lm_head(&self) -> Result<Option<crate::weights::GpuLinear>> {
        let n_out = self.cfg.vocab_size;
        let n_in = self.cfg.n_embd;
        if (n_in & 31) != 0 {
            return Ok(None);
        }
        enum SrcKind {
            Q8(*const u8),
            Bf16(*const u16),
        }
        let src = if let Some(ref h) = self.lm_head {
            match h.fmt {
                LinearFormat::Q8_0 => SrcKind::Q8(h.w.ptr as *const u8),
                LinearFormat::Bf16 => SrcKind::Bf16(h.w.ptr as *const u16),
                _ => return Ok(None),
            }
        } else if self.tok_embd_fmt == 8 {
            SrcKind::Q8(self.tok_embd.ptr as *const u8)
        } else if self.tok_embd_fmt == 30 {
            SrcKind::Bf16(self.tok_embd.ptr as *const u16)
        } else {
            return Ok(None);
        };
        let nblk = n_in / 32;
        let dst_bytes = n_out * crate::weights::q4_soa_row_bytes(nblk);
        let dst = dev_alloc(dst_bytes.max(16))?;
        unsafe {
            let rc = match src {
                SrcKind::Q8(ptr) => ops::rad_q8_0_to_q4_0(
                    self.stream,
                    ptr,
                    dst.ptr as *mut u8,
                    n_out,
                    nblk as i32,
                ),
                SrcKind::Bf16(ptr) => ops::rad_bf16_to_q4_0(
                    self.stream,
                    ptr,
                    dst.ptr as *mut u8,
                    n_out,
                    nblk as i32,
                ),
            };
            if rc != 0 {
                return Ok(None);
            }
            rad_hip::hipStreamSynchronize(self.stream);
        }
        Ok(Some(crate::weights::GpuLinear {
            w: dst,
            bias: None,
            fmt: LinearFormat::Q4_0,
            n_out,
            n_in,
            lora: Vec::new(),
        }))
    }

    pub fn lm_head_sample_with_q4(
        &mut self,
        q4_head: &crate::weights::GpuLinear,
        hidden_f32: *const f32,
        n_rows: usize,
        sample_cfg: Option<(f32, i32, f32, f32, u64)>,
    ) -> Result<Vec<i32>> {
        self.ensure_tree_state(n_rows.max(16))?;
        let s = self.stream;
        let vocab = self.cfg.vocab_size;
        let logits_ptr = self.tree_state.as_ref().unwrap().d_tree_logits.ptr as *mut f32;
        q4_head.matmul(s, hidden_f32, self.xq_buf.ptr, logits_ptr, n_rows)?;
        let st = self.tree_state.as_ref().unwrap();
        unsafe {
            if let Some((temp, top_k, top_p, min_p, seed)) = sample_cfg {
                ops_ext::rad_llm_sample_topk_topp(
                    s,
                    logits_ptr as *const f32,
                    st.d_out_toks.ptr as *mut i32,
                    vocab as i32,
                    n_rows as i32,
                    temp,
                    top_k,
                    top_p,
                    min_p,
                    seed,
                );
            } else {
                ops::rad_softcap_argmax_batch(
                    s,
                    logits_ptr,
                    self.cfg.final_logit_softcap,
                    vocab as i32,
                    vocab as i32,
                    st.d_out_toks.ptr as *mut i32,
                    n_rows as i32,
                );
            }
            rad_hip::hipStreamSynchronize(s);
        }
        let mut toks = vec![0i32; n_rows];
        let raw = unsafe { std::slice::from_raw_parts_mut(toks.as_mut_ptr() as *mut u8, n_rows * 4) };
        dev_copy_to_host(&st.d_out_toks, raw)?;
        Ok(toks)
    }

    pub fn sample_last_logits_gpu(
        &mut self,
        temp: f32,
        top_k: i32,
        top_p: f32,
        min_p: f32,
        seed: u64,
    ) -> Result<i32> {
        if self.tt_qwen4.is_some() || self.tt_muse().is_some() {
            anyhow::bail!("sample_last_logits_gpu unsupported on native tt engine");
        }
        let s = self.stream;
        let mut fast_ok = false;
        if self.logits_screened && !cfg!(target_os = "macos") && self.can_screen_lm_head(1) {
            if let Some(ref head) = self.lm_head {
                let rc = unsafe {
                    ops_ext::rad_llm_lm_head_screen_sample(
                        s,
                        head.w.ptr as *const u8,
                        8,
                        self.xq_buf.ptr as *const core::ffi::c_void,
                        std::ptr::null(),
                        self.cfg.vocab_size as i32,
                        self.cfg.n_embd as i32,
                        1,
                        -1,
                        0,
                        self.cfg.final_logit_softcap,
                        temp,
                        top_k,
                        top_p,
                        min_p,
                        seed,
                        self.d_toks.ptr as *mut i32,
                        std::ptr::null_mut(),
                    )
                };
                fast_ok = rc == 0;
            }
        }
        if !fast_ok {
            self.materialize_logits_if_screened()?;
            unsafe {
                ops_ext::rad_llm_sample_topk_topp(
                    s,
                    self.logits_buf.ptr as *const f32,
                    self.d_toks.ptr as *mut i32,
                    self.cfg.vocab_size as i32,
                    1,
                    temp,
                    top_k,
                    top_p,
                    min_p,
                    seed,
                );
            }
        }
        unsafe { rad_hip::hipStreamSynchronize(s); }
        let mut out = [0u8; 4];
        dev_copy_to_host(&self.d_toks, &mut out)?;
        Ok(i32::from_le_bytes(out))
    }

    pub fn sample_multi_logits_gpu(
        &mut self,
        idx: usize,
        temp: f32,
        top_k: i32,
        top_p: f32,
        min_p: f32,
        seed: u64,
    ) -> Result<i32> {
        self.sample_multi_logits_gpu_batch(&[(idx, temp, top_k, top_p, min_p, seed)]).map(|v| v[0])
    }

    pub fn lm_head_sample_dev(
        &mut self,
        hidden_f32: *const f32,
        n_rows: usize,
        sample_cfg: Option<(f32, i32, f32, f32, u64)>,
    ) -> Result<Vec<i32>> {
        self.ensure_tree_state(n_rows.max(16))?;
        let s = self.stream;
        let vocab = self.cfg.vocab_size;
        let logits_ptr = self.tree_state.as_ref().unwrap().d_tree_logits.ptr as *mut f32;
        if let Some(ref head) = self.lm_head {
            head.matmul(s, hidden_f32, self.xq_buf.ptr, logits_ptr, n_rows)?;
        } else {
            let n_embd = self.cfg.n_embd as i32;
            match self.tok_embd_fmt {
                41 => unsafe {
                    ops_ext::rad_llm_gemm_q1_0(s, self.tok_embd.ptr as *const u8, hidden_f32, logits_ptr, vocab as i32, n_embd, n_rows as i32);
                },
                42 => unsafe {
                    ops_ext::rad_llm_gemm_q2_0(s, self.tok_embd.ptr as *const u8, hidden_f32, logits_ptr, vocab as i32, n_embd, n_rows as i32);
                },
                8 => unsafe {
                    ops::rad_quantize_q8_1(s, hidden_f32, self.xq_buf.ptr, n_embd, n_rows as i32);
                    ops::rad_gemm_q8_0_sudot4(s, self.tok_embd.ptr as *const u8, self.xq_buf.ptr, logits_ptr, vocab as i32, n_embd, n_rows as i32);
                },
                2 => unsafe {
                    ops::rad_quantize_q8_1(s, hidden_f32, self.xq_buf.ptr, n_embd, n_rows as i32);
                    ops::rad_gemm_q4_0_sudot4(s, self.tok_embd.ptr as *const u8, self.xq_buf.ptr, logits_ptr, vocab as i32, n_embd, n_rows as i32);
                },
                30 => unsafe {
                    ops::rad_gemm_bf16(s, self.tok_embd.ptr as *const u16, hidden_f32, logits_ptr, vocab as i32, n_embd, n_rows as i32);
                },
                _ => unsafe {
                    ops::rad_gemm_f32(s, self.tok_embd.ptr as *const f32, hidden_f32, logits_ptr, vocab as i32, n_embd, n_rows as i32);
                },
            }
        }
        let st = self.tree_state.as_ref().unwrap();
        unsafe {
            if let Some((temp, top_k, top_p, min_p, seed)) = sample_cfg {
                ops_ext::rad_llm_sample_topk_topp(
                    s,
                    logits_ptr as *const f32,
                    st.d_out_toks.ptr as *mut i32,
                    vocab as i32,
                    n_rows as i32,
                    temp,
                    top_k,
                    top_p,
                    min_p,
                    seed,
                );
            } else {
                ops::rad_softcap_argmax_batch(
                    s,
                    logits_ptr,
                    self.cfg.final_logit_softcap,
                    vocab as i32,
                    vocab as i32,
                    st.d_out_toks.ptr as *mut i32,
                    n_rows as i32,
                );
            }
            rad_hip::hipStreamSynchronize(s);
        }
        let mut toks = vec![0i32; n_rows];
        let raw = unsafe { std::slice::from_raw_parts_mut(toks.as_mut_ptr() as *mut u8, n_rows * 4) };
        dev_copy_to_host(&st.d_out_toks, raw)?;
        Ok(toks)
    }

    pub fn lm_head_logits_into_tree_buf(
        &mut self,
        q4_head: Option<&crate::weights::GpuLinear>,
        hidden_f32: *const f32,
        n_rows: usize,
    ) -> Result<*const f32> {
        self.ensure_tree_state(n_rows.max(16))?;
        let s = self.stream;
        let vocab = self.cfg.vocab_size;
        let logits_ptr = self.tree_state.as_ref().unwrap().d_tree_logits.ptr as *mut f32;
        if let Some(q4h) = q4_head {
            q4h.matmul(s, hidden_f32, self.xq_buf.ptr, logits_ptr, n_rows)?;
        } else if let Some(ref head) = self.lm_head {
            head.matmul(s, hidden_f32, self.xq_buf.ptr, logits_ptr, n_rows)?;
        } else {
            let n_embd = self.cfg.n_embd as i32;
            match self.tok_embd_fmt {
                41 => unsafe {
                    ops_ext::rad_llm_gemm_q1_0(s, self.tok_embd.ptr as *const u8, hidden_f32, logits_ptr, vocab as i32, n_embd, n_rows as i32);
                },
                42 => unsafe {
                    ops_ext::rad_llm_gemm_q2_0(s, self.tok_embd.ptr as *const u8, hidden_f32, logits_ptr, vocab as i32, n_embd, n_rows as i32);
                },
                8 => unsafe {
                    ops::rad_quantize_q8_1(s, hidden_f32, self.xq_buf.ptr, n_embd, n_rows as i32);
                    ops::rad_gemm_q8_0_sudot4(s, self.tok_embd.ptr as *const u8, self.xq_buf.ptr, logits_ptr, vocab as i32, n_embd, n_rows as i32);
                },
                2 => unsafe {
                    ops::rad_quantize_q8_1(s, hidden_f32, self.xq_buf.ptr, n_embd, n_rows as i32);
                    ops::rad_gemm_q4_0_sudot4(s, self.tok_embd.ptr as *const u8, self.xq_buf.ptr, logits_ptr, vocab as i32, n_embd, n_rows as i32);
                },
                30 => unsafe {
                    ops::rad_gemm_bf16(s, self.tok_embd.ptr as *const u16, hidden_f32, logits_ptr, vocab as i32, n_embd, n_rows as i32);
                },
                _ => unsafe {
                    ops::rad_gemm_f32(s, self.tok_embd.ptr as *const f32, hidden_f32, logits_ptr, vocab as i32, n_embd, n_rows as i32);
                },
            }
        }
        Ok(logits_ptr as *const f32)
    }

    pub fn shortlist_lm_head_params(
        &self,
        q4_head: Option<&crate::weights::GpuLinear>,
    ) -> Option<(*const u8, *const u16, i32, f32)> {
        let cap = self.cfg.final_logit_softcap;
        if let Some(q4h) = q4_head {
            if matches!(q4h.fmt, LinearFormat::Q4_0) {
                return Some((q4h.w.ptr as *const u8, std::ptr::null(), 1, cap));
            }
            if matches!(q4h.fmt, LinearFormat::Bf16) {
                return Some((std::ptr::null(), q4h.w.ptr as *const u16, 0, cap));
            }
        }
        if let Some(ref head) = self.lm_head {
            if matches!(head.fmt, LinearFormat::Q4_0) {
                return Some((head.w.ptr as *const u8, std::ptr::null(), 1, cap));
            }
            if matches!(head.fmt, LinearFormat::Bf16) {
                return Some((std::ptr::null(), head.w.ptr as *const u16, 0, cap));
            }
        } else if self.tok_embd_fmt == 2 {
            return Some((self.tok_embd.ptr as *const u8, std::ptr::null(), 1, cap));
        } else if self.tok_embd_fmt == 30 {
            return Some((std::ptr::null(), self.tok_embd.ptr as *const u16, 0, cap));
        }
        None
    }

    pub fn prefill_for_mtp(&mut self, tokens: &[i32]) -> Result<(i32, DevBuf)> {
        if tokens.is_empty() {
            anyhow::bail!("empty prompt");
        }
        self.reset();
        let total = tokens.len();
        let hid_dim = self.hc.as_ref().map(|h| h.hc_dim).unwrap_or(self.cfg.n_embd);
        let d_hiddens = dev_alloc(total * hid_dim * 4)?;
        let s = self.stream;
        let mut off = 0usize;
        while off < total {
            let chunk = (total - off).min(self.max_batch);
            let pos_ids: Vec<i32> = (off..off + chunk).map(|i| i as i32).collect();
            self.forward_chunk_ext(Some(&tokens[off..off + chunk]), None, &pos_ids, off, None, None, None)?;
            let src_ptr = self.hc.as_ref().map(|h| h.streams.ptr).unwrap_or(self.cur.ptr);
            unsafe {
                let dst = (d_hiddens.ptr as *mut f32).add(off * hid_dim) as *mut core::ffi::c_void;
                rad_hip::hipMemcpyAsync(dst, src_ptr, chunk * hid_dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
            }
            off += chunk;
            self.pos = off;
        }
        let last_chunk_len = ((total - 1) % self.max_batch) + 1;
        let first_tok = self.compute_last_logits_and_argmax(last_chunk_len - 1)?;
        Ok((first_tok, d_hiddens))
    }

    pub fn lm_head_sample_into_dev(
        &mut self,
        q4_head: Option<&crate::weights::GpuLinear>,
        hidden_f32: *const f32,
        prequant_xq: Option<*const std::ffi::c_void>,
        d_tok_out: *mut i32,
        sample_cfg: Option<(f32, i32, f32, f32, u64)>,
        vocab_limit: Option<usize>,
    ) -> Result<()> {
        self.ensure_tree_state(16)?;
        let s = self.stream;
        let full_vocab = self.cfg.vocab_size;
        if q4_head.is_none() {
            let (use_sub, n_sub) = match vocab_limit {
                Some(vl) if vl > 0 && vl < full_vocab => (1, vl),
                _ => (0, 0),
            };
            if self.lm_head_screen_draft_into_dev(hidden_f32, prequant_xq, d_tok_out, std::ptr::null_mut(), sample_cfg, use_sub, n_sub) {
                return Ok(());
            }
        }
        let logits_ptr = self.tree_state.as_ref().unwrap().d_tree_logits.ptr as *mut f32;
        let mut eff_vocab = full_vocab;
        if let Some(q4h) = q4_head {
            if let Some(vl) = vocab_limit {
                if vl > 0 && vl < full_vocab && (vl & 31) == 0 && matches!(q4h.fmt, LinearFormat::Q4_0) {
                    eff_vocab = vl;
                }
            }
            if let Some(xq) = prequant_xq {
                q4h.matmul_prequant_rows(s, xq, hidden_f32, logits_ptr, 1, eff_vocab)?;
            } else {
                if eff_vocab < full_vocab {
                    unsafe { ops::rad_quantize_q8_1(s, hidden_f32, self.xq_buf.ptr, self.cfg.n_embd as i32, 1); }
                    q4h.matmul_prequant_rows(s, self.xq_buf.ptr, hidden_f32, logits_ptr, 1, eff_vocab)?;
                } else {
                    q4h.matmul(s, hidden_f32, self.xq_buf.ptr, logits_ptr, 1)?;
                }
            }
        } else if let Some(ref head) = self.lm_head {
            if let Some(vl) = vocab_limit {
                if vl > 0 && vl < full_vocab && (vl & 31) == 0 && matches!(head.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) {
                    eff_vocab = vl;
                }
            }
            if let Some(xq) = prequant_xq {
                if matches!(head.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) {
                    head.matmul_prequant_rows(s, xq, hidden_f32, logits_ptr, 1, eff_vocab)?;
                } else {
                    head.matmul(s, hidden_f32, self.xq_buf.ptr, logits_ptr, 1)?;
                }
            } else if eff_vocab < full_vocab && matches!(head.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) {
                unsafe { ops::rad_quantize_q8_1(s, hidden_f32, self.xq_buf.ptr, self.cfg.n_embd as i32, 1); }
                head.matmul_prequant_rows(s, self.xq_buf.ptr, hidden_f32, logits_ptr, 1, eff_vocab)?;
            } else {
                head.matmul(s, hidden_f32, self.xq_buf.ptr, logits_ptr, 1)?;
            }
        } else {
            let n_embd = self.cfg.n_embd as i32;
            match self.tok_embd_fmt {
                8 => unsafe {
                    let xq_p = match prequant_xq {
                        Some(p) => p,
                        None => {
                            ops::rad_quantize_q8_1(s, hidden_f32, self.xq_buf.ptr, n_embd, 1);
                            self.xq_buf.ptr as *const std::ffi::c_void
                        }
                    };
                    ops::rad_gemm_q8_0_sudot4(s, self.tok_embd.ptr as *const u8, xq_p, logits_ptr, full_vocab as i32, n_embd, 1);
                },
                2 => unsafe {
                    let xq_p = match prequant_xq {
                        Some(p) => p,
                        None => {
                            ops::rad_quantize_q8_1(s, hidden_f32, self.xq_buf.ptr, n_embd, 1);
                            self.xq_buf.ptr as *const std::ffi::c_void
                        }
                    };
                    ops::rad_gemm_q4_0_sudot4(s, self.tok_embd.ptr as *const u8, xq_p, logits_ptr, full_vocab as i32, n_embd, 1);
                },
                30 => unsafe {
                    ops::rad_gemm_bf16(s, self.tok_embd.ptr as *const u16, hidden_f32, logits_ptr, full_vocab as i32, n_embd, 1);
                },
                _ => unsafe {
                    ops::rad_gemm_f32(s, self.tok_embd.ptr as *const f32, hidden_f32, logits_ptr, full_vocab as i32, n_embd, 1);
                },
            }
        }
        unsafe {
            if let Some((temp, top_k, top_p, min_p, seed)) = sample_cfg {
                if temp > 1e-5 {
                    ops_ext::rad_llm_sample_topk_topp(
                        s,
                        logits_ptr as *const f32,
                        d_tok_out,
                        eff_vocab as i32,
                        1,
                        temp,
                        top_k,
                        top_p,
                        min_p,
                        seed,
                    );
                } else {
                    ops::rad_softcap_argmax_batch(
                        s,
                        logits_ptr,
                        self.cfg.final_logit_softcap,
                        eff_vocab as i32,
                        eff_vocab as i32,
                        d_tok_out,
                        1,
                    );
                }
            } else {
                ops::rad_softcap_argmax_batch(
                    s,
                    logits_ptr,
                    self.cfg.final_logit_softcap,
                    eff_vocab as i32,
                    eff_vocab as i32,
                    d_tok_out,
                    1,
                );
            }
        }
        Ok(())
    }

    pub fn verify_mtp_chain(
        &mut self,
        chain_tokens: &[i32],
        sample_cfg: Option<(f32, i32, f32, f32, u64)>,
    ) -> Result<Vec<i32>> {
        let b = chain_tokens.len();
        if b == 0 || b > 128 {
            anyhow::bail!("invalid mtp chain len {b}");
        }
        let parents: Vec<i32> = (0..b).map(|i| i as i32 - 1).collect();
        let depths: Vec<i32> = (0..b).map(|i| i as i32).collect();
        let anc: Vec<u64> = (0..b).map(|i| if i >= 63 { u64::MAX } else { (1u64 << (i + 1)) - 1 }).collect();
        self.verify_ubtree_ext(chain_tokens, &parents, &depths, &anc, &[], sample_cfg)
    }

    pub fn prefill_export_dstreamer_trace(
        &mut self,
        tokens: &[i32],
        kv_layers: &[usize],
        tap_layers: &[usize],
    ) -> Result<(Vec<u16>, Vec<u16>, Vec<Vec<u16>>, Vec<Vec<u16>>)> {
        if tokens.is_empty() {
            anyhow::bail!("empty token sequence for dStreamer trace export");
        }
        if self.kv_tq_bits != 0 {
            anyhow::bail!("dStreamer trace export requires f16 target KV cache");
        }
        self.reset();
        let total = tokens.len();
        let n_embd = self.cfg.n_embd;
        let n_embd_i = n_embd as i32;
        let s = self.stream;
        let hc_has_out_norm = self.hc.as_ref().map(|h| h.out_norm.is_some()).unwrap_or(false);
        let mut h_tgt_f16 = Vec::with_capacity(total * n_embd);
        let mut taps_f16 = Vec::with_capacity(total * tap_layers.len() * n_embd);
        let mut chunk_f32 = vec![0.0f32; self.max_batch * n_embd];
        let mut off = 0usize;
        while off < total {
            let chunk = (total - off).min(self.max_batch);
            let pos_ids: Vec<i32> = (off..off + chunk).map(|i| i as i32).collect();
            if !tap_layers.is_empty() {
                let mut cap: Vec<(usize, Vec<f32>)> = tap_layers
                    .iter()
                    .map(|&lid| (lid + 1, Vec::new()))
                    .collect();
                self.forward_chunk_ext(Some(&tokens[off..off + chunk]), None, &pos_ids, off, None, Some(&mut cap), None)?;
                for t in 0..chunk {
                    for (_, buf) in &cap {
                        if buf.len() >= (t + 1) * n_embd {
                            for &v in &buf[t * n_embd..(t + 1) * n_embd] {
                                taps_f16.push(f32_to_f16_bits_std(v));
                            }
                        } else {
                            for _ in 0..n_embd {
                                taps_f16.push(0);
                            }
                        }
                    }
                }
            } else {
                self.forward_chunk_ext(Some(&tokens[off..off + chunk]), None, &pos_ids, off, None, None, None)?;
            }
            let base_ptr = if hc_has_out_norm {
                self.cur.ptr as *const f32
            } else {
                unsafe {
                    ops_ext::rad_llm_rmsnorm(
                        s,
                        self.cur.ptr as *const f32,
                        self.out_norm.ptr as *const f32,
                        self.norm_buf.ptr as *mut f32,
                        n_embd_i,
                        chunk as i32,
                        self.cfg.rms_eps,
                        self.cfg.norm_weight_offset,
                    );
                }
                self.norm_buf.ptr as *const f32
            };
            let head_ptr = if self.rot_lm_head {
                if let Some(ref h) = self.hadamard {
                    unsafe {
                        ops_ext::rad_llm_fwht(
                            s,
                            base_ptr,
                            h.signs_ptr(n_embd),
                            self.rot_buf.ptr as *mut f32,
                            n_embd_i,
                            chunk as i32,
                            h.block_size as i32,
                            h.fwd_mode(),
                            0,
                            0,
                            0,
                        );
                    }
                    self.rot_buf.ptr as *const f32
                } else {
                    base_ptr
                }
            } else {
                base_ptr
            };
            unsafe {
                rad_hip::hipStreamSynchronize(s);
                let rc = rad_hip::hipMemcpy(
                    chunk_f32.as_mut_ptr() as *mut core::ffi::c_void,
                    head_ptr as *const core::ffi::c_void,
                    chunk * n_embd * 4,
                    rad_hip::HIP_MEMCPY_DEVICE_TO_HOST,
                );
                if rc != rad_hip::HIP_SUCCESS {
                    anyhow::bail!("dStreamer trace h_tgt memcpy failed rc={rc}");
                }
            }
            for &v in &chunk_f32[..chunk * n_embd] {
                h_tgt_f16.push(f32_to_f16_bits_std(v));
            }
            off += chunk;
            self.pos = off;
        }
        unsafe { rad_hip::hipStreamSynchronize(s); }
        let kv_elems = total * self.cfg.n_head_kv * self.cfg.head_dim;
        let mut ks = Vec::with_capacity(kv_layers.len());
        let mut vs = Vec::with_capacity(kv_layers.len());
        for &li in kv_layers {
            let kv = self.target_kv_view(0, li)?;
            let mut k_host = vec![0u16; kv_elems];
            let mut v_host = vec![0u16; kv_elems];
            unsafe {
                let rck = rad_hip::hipMemcpy(
                    k_host.as_mut_ptr() as *mut core::ffi::c_void,
                    kv.k_ptr,
                    kv_elems * 2,
                    rad_hip::HIP_MEMCPY_DEVICE_TO_HOST,
                );
                let rcv = rad_hip::hipMemcpy(
                    v_host.as_mut_ptr() as *mut core::ffi::c_void,
                    kv.v_ptr,
                    kv_elems * 2,
                    rad_hip::HIP_MEMCPY_DEVICE_TO_HOST,
                );
                if rck != rad_hip::HIP_SUCCESS || rcv != rad_hip::HIP_SUCCESS {
                    anyhow::bail!("dStreamer trace KV memcpy failed layer={li} rck={rck} rcv={rcv}");
                }
            }
            ks.push(k_host);
            vs.push(v_host);
        }
        Ok((h_tgt_f16, taps_f16, ks, vs))
    }

    pub fn export_embed_and_lm_head_f16(&mut self, token_ids: &[i32]) -> Result<(Vec<u16>, Vec<u16>)> {
        let use_full = token_ids.is_empty();
        let n_embd = self.cfg.n_embd;
        let vocab = self.cfg.vocab_size;
        let n_sub = if use_full { vocab } else { token_ids.len() };
        let s = self.stream;

        let mut emb_f16 = vec![0u16; n_sub * n_embd];
        let mut d_tok = dev_alloc(256 * 4)?;
        let d_emb = dev_alloc(256 * n_embd * 4)?;
        let mut emb_chunk = vec![0.0f32; 256 * n_embd];
        let mut id_chunk = vec![0i32; 256];
        let mut off = 0usize;
        while off < n_sub {
            let chunk = (n_sub - off).min(256);
            let ids_slice: &[i32] = if use_full {
                for r in 0..chunk {
                    id_chunk[r] = (off + r) as i32;
                }
                &id_chunk[..chunk]
            } else {
                &token_ids[off..off + chunk]
            };
            let tb = unsafe { std::slice::from_raw_parts(ids_slice.as_ptr() as *const u8, chunk * 4) };
            dev_copy_from(&mut d_tok, tb, Some(s))?;
            self.embed_tokens_into_dev_on(s, d_tok.ptr as *const i32, d_emb.ptr as *mut f32, chunk)?;
            unsafe { rad_hip::hipStreamSynchronize(s); }
            let eraw = unsafe { std::slice::from_raw_parts_mut(emb_chunk.as_mut_ptr() as *mut u8, chunk * n_embd * 4) };
            dev_copy_to_host(&d_emb, eraw)?;
            for i in 0..(chunk * n_embd) {
                emb_f16[off * n_embd + i] = f32_to_f16_bits_std(emb_chunk[i]);
            }
            off += chunk;
        }

        let mut lm_f16 = vec![0u16; n_sub * n_embd];
        let b_step = 32usize;
        self.ensure_tree_state(b_step)?;
        let mut d_eye = dev_alloc(b_step * n_embd * 4)?;
        let mut eye_host = vec![0.0f32; b_step * n_embd];
        let mut logits_host = vec![0.0f32; b_step * vocab];
        let mut d0 = 0usize;
        while d0 < n_embd {
            let chunk = (n_embd - d0).min(b_step);
            eye_host[..chunk * n_embd].fill(0.0);
            for r in 0..chunk {
                eye_host[r * n_embd + d0 + r] = 1.0;
            }
            let eb = unsafe { std::slice::from_raw_parts(eye_host.as_ptr() as *const u8, chunk * n_embd * 4) };
            dev_copy_from(&mut d_eye, eb, Some(s))?;
            let logits_ptr = self.lm_head_logits_into_tree_buf(None, d_eye.ptr as *const f32, chunk)?;
            unsafe {
                rad_hip::hipStreamSynchronize(s);
                let rc = rad_hip::hipMemcpy(
                    logits_host.as_mut_ptr() as *mut core::ffi::c_void,
                    logits_ptr as *const core::ffi::c_void,
                    chunk * vocab * 4,
                    rad_hip::HIP_MEMCPY_DEVICE_TO_HOST,
                );
                if rc != rad_hip::HIP_SUCCESS {
                    anyhow::bail!("dStreamer export lm_head memcpy failed rc={rc}");
                }
            }
            for r in 0..chunk {
                let row = &logits_host[r * vocab..(r + 1) * vocab];
                let col = d0 + r;
                if use_full {
                    for vid in 0..vocab {
                        lm_f16[vid * n_embd + col] = f32_to_f16_bits_std(row[vid]);
                    }
                } else {
                    for (si, &tid) in token_ids.iter().enumerate() {
                        let v = row.get(tid as usize).copied().unwrap_or(0.0);
                        lm_f16[si * n_embd + col] = f32_to_f16_bits_std(v);
                    }
                }
            }
            d0 += chunk;
        }
        Ok((emb_f16, lm_f16))
    }

    fn probe_linear_f32(&mut self, lin: &crate::weights::GpuLinear) -> Result<Vec<f32>> {
        let n_out = lin.n_out;
        let n_in = lin.n_in;
        let s = self.stream;
        let b_step = 64usize;
        let mut d_eye = dev_alloc(b_step * n_in * 4)?;
        let d_out = dev_alloc(b_step * n_out * 4)?;
        let d_xq = dev_alloc(b_step * ((n_in + 31) / 32) * 40 + 64)?;
        let mut eye_host = vec![0.0f32; b_step * n_in];
        let mut out_host = vec![0.0f32; b_step * n_out];
        let mut mat = vec![0.0f32; n_out * n_in];
        let mut d0 = 0usize;
        while d0 < n_in {
            let chunk = (n_in - d0).min(b_step);
            eye_host[..chunk * n_in].fill(0.0);
            for r in 0..chunk {
                eye_host[r * n_in + d0 + r] = 1.0;
            }
            let eb = unsafe { std::slice::from_raw_parts(eye_host.as_ptr() as *const u8, chunk * n_in * 4) };
            dev_copy_from(&mut d_eye, eb, Some(s))?;
            lin.matmul(s, d_eye.ptr as *const f32, d_xq.ptr, d_out.ptr as *mut f32, chunk)?;
            unsafe { rad_hip::hipStreamSynchronize(s); }
            let ob = unsafe { std::slice::from_raw_parts_mut(out_host.as_mut_ptr() as *mut u8, chunk * n_out * 4) };
            dev_copy_to_host(&d_out, ob)?;
            for r in 0..chunk {
                let col = d0 + r;
                let src = &out_host[r * n_out..(r + 1) * n_out];
                for o in 0..n_out {
                    mat[o * n_in + col] = src[o];
                }
            }
            d0 += chunk;
        }
        Ok(mat)
    }

    pub fn export_pretrained_dstreamer_init(
        &mut self,
        kv_layers: &[usize],
        out_safetensors: &std::path::Path,
    ) -> Result<(usize, usize)> {
        let n_embd = self.cfg.n_embd;
        let n_head = self.cfg.n_head;
        let n_kv = self.cfg.n_head_kv;
        let dh = self.cfg.head_dim;
        let off = self.cfg.norm_weight_offset;
        let read_norm = |buf: &DevBuf, len: usize| -> Result<Vec<f32>> {
            let mut v = vec![0.0f32; len];
            let raw = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, len * 4) };
            dev_copy_to_host(buf, raw)?;
            if off != 0.0 {
                for x in &mut v {
                    *x += off;
                }
            }
            Ok(v)
        };
        let mut owned: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let mut mlp_rank_out = 512usize;
        for (i, &li) in kv_layers.iter().enumerate() {
            let p = format!("model.adapter_layers.{i}");
            let (in_norm, pa_norm, qn, kn, q_has_gate, wq_raw, wk_raw, wv_raw, wo_raw, gu_raw, dn_raw, rank) = {
                let layer = &self.layers[li];
                let in_n = if self.hc.is_some() {
                    vec![1.0f32; n_embd]
                } else {
                    read_norm(&layer.attn_norm, n_embd)?
                };
                let pa_n = if self.hc.is_some() {
                    vec![1.0f32; n_embd]
                } else {
                    read_norm(&layer.ffn_norm, n_embd)?
                };
                let qn = match layer.q_norm {
                    Some(ref b) => read_norm(b, dh)?,
                    None => vec![1.0f32; dh],
                };
                let kn = match layer.k_norm {
                    Some(ref b) => read_norm(b, dh)?,
                    None => vec![1.0f32; dh],
                };
                let gqa = match &layer.attn {
                    StdAttn::Gqa(g) => g,
                    _ => anyhow::bail!("layer {li} is not GQA"),
                };
                let wq_p = &gqa.wq as *const crate::weights::GpuLinear;
                let wk_p = &gqa.wk as *const crate::weights::GpuLinear;
                let wv_p = &gqa.wv as *const crate::weights::GpuLinear;
                let wo_p = &gqa.wo as *const crate::weights::GpuLinear;
                let qhg = gqa.q_has_gate;
                let mlp_ptrs: Option<(*const crate::weights::GpuLinear, *const crate::weights::GpuLinear, *const crate::weights::GpuLinear)> = match &layer.ffn {
                    StdFfn::Dense(d) => Some((&d.w_gate, &d.w_up, &d.w_down)),
                    StdFfn::MoeStacked(m) => m.shared.as_ref().map(|d| (&d.w_gate as *const _, &d.w_up as *const _, &d.w_down as *const _)),
                    StdFfn::Moe(m) => m.shared.as_ref().map(|d| (&d.w_gate as *const _, &d.w_up as *const _, &d.w_down as *const _)),
                };
                let wq_r = unsafe { self.probe_linear_f32(&*wq_p)? };
                let wk_r = unsafe { self.probe_linear_f32(&*wk_p)? };
                let wv_r = unsafe { self.probe_linear_f32(&*wv_p)? };
                let wo_r = unsafe { self.probe_linear_f32(&*wo_p)? };
                let (gu_r, dn_r, rk) = if let Some((gp, up, dp)) = mlp_ptrs {
                    let g_r = unsafe { self.probe_linear_f32(&*gp)? };
                    let u_r = unsafe { self.probe_linear_f32(&*up)? };
                    let d_r = unsafe { self.probe_linear_f32(&*dp)? };
                    let rk = unsafe { (*gp).n_out };
                    let mut gu = Vec::with_capacity(2 * rk * n_embd);
                    gu.extend_from_slice(&g_r);
                    gu.extend_from_slice(&u_r);
                    (gu, d_r, rk)
                } else {
                    (vec![0.0f32; 2 * 512 * n_embd], vec![0.0f32; n_embd * 512], 512)
                };
                (in_n, pa_n, qn, kn, qhg, wq_r, wk_r, wv_r, wo_r, gu_r, dn_r, rk)
            };
            let wq_clean = if q_has_gate {
                let mut q = vec![0.0f32; n_head * dh * n_embd];
                for h in 0..n_head {
                    let src_r0 = h * 2 * dh;
                    let dst_r0 = h * dh;
                    for d in 0..dh {
                        let s0 = (src_r0 + d) * n_embd;
                        let d0 = (dst_r0 + d) * n_embd;
                        q[d0..d0 + n_embd].copy_from_slice(&wq_raw[s0..s0 + n_embd]);
                    }
                }
                q
            } else {
                wq_raw
            };
            mlp_rank_out = rank;
            owned.push((format!("{p}.input_layernorm.weight"), vec![n_embd], in_norm));
            owned.push((format!("{p}.post_attention_layernorm.weight"), vec![n_embd], pa_norm));
            owned.push((format!("{p}.q_norm.weight"), vec![dh], qn));
            owned.push((format!("{p}.k_norm.weight"), vec![dh], kn));
            owned.push((format!("{p}.q_proj.weight"), vec![n_head * dh, n_embd], wq_clean));
            owned.push((format!("{p}.k_proj.weight"), vec![n_kv * dh, n_embd], wk_raw));
            owned.push((format!("{p}.v_proj.weight"), vec![n_kv * dh, n_embd], wv_raw));
            owned.push((format!("{p}.o_proj.weight"), vec![n_embd, n_head * dh], wo_raw));
            owned.push((format!("{p}.gate_up_proj.weight"), vec![2 * rank, n_embd], gu_raw));
            owned.push((format!("{p}.down_proj.weight"), vec![n_embd, rank], dn_raw));
        }
        let out_n = if let Some(ref hc) = self.hc {
            if let Some(ref nb) = hc.out_norm {
                read_norm(nb, n_embd)?
            } else {
                read_norm(&self.out_norm, n_embd)?
            }
        } else {
            read_norm(&self.out_norm, n_embd)?
        };
        owned.push(("model.adapter_norm.weight".to_string(), vec![n_embd], out_n));
        let refs: Vec<(&str, &[usize], &[f32])> = owned
            .iter()
            .map(|(k, s, v)| (k.as_str(), s.as_slice(), v.as_slice()))
            .collect();
        crate::pt_loader::write_safetensors_bf16(out_safetensors, &refs)?;
        Ok((n_head, mlp_rank_out))
    }
}

fn f32_to_f16_bits_std(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x7FFFFF;
    if exp == 255 {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (frac | 0x800000) >> (1 - e + 13);
        return sign | (m as u16);
    }
    let f = (frac + 0x1000) >> 13;
    if f >= 0x400 {
        let e2 = e + 1;
        if e2 >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((e2 as u16) << 10);
    }
    sign | ((e as u16) << 10) | (f as u16)
}
