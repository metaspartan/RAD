use anyhow::Result;
use core::ffi::c_void;
use rad_cuda::comm::Tp2Comm;
use rad_cuda::{CudaCapturedGraph, CudaFail, CudaStream};
use crate::cuda_ops;
use crate::engine::{build_sampling_dist, dspark_pos_shift, dspark_qnorm_enabled, sample_from_dist, tap_slot_before_layer, tune_use_multi_knapsack, use_i4_for, Dsv41Engine, SamplingParams, COMP_RAW_RING, MAX_BATCH, MAX_DECODE_BATCH, MAX_DEC_PREFILL, MAX_KV_SLOTS, NEUTRAL_EMA_POS_ACC, SW_DEC_SLOT_RING, SW_SLOT_RING};
use crate::mtp::{init_sp_ctx, sam_soft_prior_lookup, DsparkMtp, RadMarkovMultiState, RadSamSpTable};

fn multi_c8_blk4() -> bool {
    static C8_BLK4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C8_BLK4.get_or_init(|| std::env::var("RAD_C8_BLK4").map(|v| v != "0" && v.to_lowercase() != "false").unwrap_or(false))
}

fn knapsack_multi_alloc<F: Fn(usize) -> f32>(p_acc: &[Vec<f32>], rem_tokens: &[usize], max_k: usize, tot_cap: usize, draft_ms: f32, ver_ms_at: F) -> Vec<usize> {
    let n_users = p_acc.len();
    let mut e_tab: Vec<Vec<f32>> = Vec::with_capacity(n_users);
    for u in 0..n_users {
        let mut row = Vec::with_capacity(max_k + 1);
        row.push(0.0f32);
        row.push(1.0f32);
        let mut pc = 1.0f32;
        let mut ee = 1.0f32;
        for &p in p_acc[u].iter().take(max_k.saturating_sub(1)) {
            pc *= p;
            ee += pc;
            row.push(ee);
        }
        e_tab.push(row);
    }
    let mut min_rem_u = usize::MAX;
    let mut max_rem_u = 1usize;
    for u in 0..n_users {
        let r = rem_tokens.get(u).copied().unwrap_or(max_k).max(1);
        if r < min_rem_u {
            min_rem_u = r;
        }
        if r > max_rem_u {
            max_rem_u = r;
        }
    }
    if min_rem_u == usize::MAX {
        min_rem_u = 1;
    }
    let min_rem = min_rem_u as f32;
    let uniform_rem = max_rem_u.saturating_sub(min_rem_u) <= 4;
    let mut lag_w: Vec<f32> = Vec::with_capacity(n_users);
    let mut cap_u: Vec<usize> = Vec::with_capacity(n_users);
    for u in 0..n_users {
        let rem = rem_tokens.get(u).copied().unwrap_or(max_k).max(1);
        let w = if uniform_rem {
            1.0f32
        } else {
            let abs_lag = rem.saturating_sub(min_rem_u).min(40) as f32;
            let ratio_w = ((rem as f32) / min_rem).powf(1.55f32);
            (ratio_w + 0.06f32 * abs_lag).min(3.5f32)
        };
        lag_w.push(w);
        let cu = if n_users > 1 && p_acc[u].first().copied().unwrap_or(0.5f32) < 0.25f32 {
            2usize.min(e_tab[u].len().saturating_sub(1))
        } else {
            e_tab[u].len().saturating_sub(1)
        };
        cap_u.push(cu.min(rem).max(1));
    }
    let cap = tot_cap.clamp(n_users, n_users * max_k);
    let mut ks = vec![1usize; n_users];
    let mut cur_m = n_users;
    let mut cur_e_w: f32 = lag_w.iter().sum();
    let mut best_ks = ks.clone();
    let floor4 = cap >= 4 && cap_u.iter().sum::<usize>() >= 4;
    let mut best_rate = if floor4 { -1.0f32 } else { cur_e_w / (draft_ms + ver_ms_at(cur_m)) };
    while cur_m < cap {
        let mut best_u = None;
        let mut best_score = -1.0f32;
        let mut best_g = -1.0f32;
        for u in 0..n_users {
            let ku = ks[u];
            if ku < cap_u[u] && ku + 1 < e_tab[u].len() {
                let g = e_tab[u][ku + 1] - e_tab[u][ku];
                let sc = g * lag_w[u];
                if sc > best_score {
                    best_score = sc;
                    best_g = g;
                    best_u = Some(u);
                }
            }
        }
        let Some(u) = best_u else {
            break;
        };
        if best_g < 0.04f32 && !(floor4 && cur_m < 4) {
            break;
        }
        ks[u] += 1;
        cur_m += 1;
        cur_e_w += best_score;
        if matches!(cur_m, 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 24 | 28 | 32 | 36 | 40 | 44 | 48) {
            let rate = cur_e_w / (draft_ms + ver_ms_at(cur_m));
            if rate > best_rate {
                best_rate = rate;
                best_ks = ks.clone();
            }
        }
    }
    best_ks
}

impl Dsv41Engine {
    #[allow(dead_code)]
    pub fn set_kv_slot(&mut self, base: usize, ctx: usize) {
        self.set_kv_slot_with_dsa(base, ctx, true);
    }

    pub fn set_kv_slot_with_dsa(&mut self, base: usize, ctx: usize, dsa_valid: bool) {
        self.kv_slot_base = base;
        self.kv_slot_ctx = ctx.min(self.max_ctx.saturating_sub(base)).max(1);
        self.kv_raw_base = (base / self.kv_slot_ctx).min(MAX_KV_SLOTS - 1) * SW_SLOT_RING;
        self.dsa_slot_valid = dsa_valid;
    }

    pub fn set_kv_slot_synced(&mut self, base: usize, ctx: usize, comm: &mut Tp2Comm) -> Result<()> {
        self.set_kv_slot_synced_dsa(base, ctx, true, comm)
    }

    pub fn set_kv_slot_synced_dsa(&mut self, base: usize, ctx: usize, dsa_valid: bool, comm: &mut Tp2Comm) -> Result<()> {
        comm.broadcast_cmd_u32s(9u32, &[base as u32, ctx as u32, if dsa_valid { 1 } else { 0 }])?;
        self.set_kv_slot_with_dsa(base, ctx, dsa_valid);
        Ok(())
    }

    #[allow(dead_code)]
    pub fn reset_slot_spec_state_synced(&mut self, comm: &mut Tp2Comm) -> Result<()> {
        let hfd_s = self.kv_raw_base / SW_SLOT_RING;
        self.reset_only_slot_spec_state_synced(hfd_s, false, comm)
    }

    pub fn reset_only_slot_spec_state_synced(&mut self, slot: usize, preserve_active: bool, comm: &mut Tp2Comm) -> Result<()> {
        let hfd_s = slot.min(MAX_KV_SLOTS - 1);
        comm.broadcast_cmd_u32s(23u32, &[hfd_s as u32])?;
        self.hfd_reset_slot(hfd_s);
        let mut st = crate::engine::SlotSpecState::default();
        st.platt_a0 = 0.50f32 * self.global_platt_a0 + 0.50f32 * 1.0f32;
        st.platt_b0 = 0.50f32 * self.global_platt_b0 + 0.50f32 * 0.55f32;
        st.platt_a1 = 0.50f32 * self.global_platt_a1 + 0.50f32 * 1.0f32;
        st.platt_b1 = 0.50f32 * self.global_platt_b1 + 0.50f32 * 0.55f32;
        st.platt_apg = 0.50f32 * self.global_platt_apg + 0.50f32 * 1.0f32;
        st.platt_bpg = 0.50f32 * self.global_platt_bpg + 0.50f32 * 1.65f32;
        st.platt_ab2 = 0.50f32 * self.global_platt_ab2 + 0.50f32 * 1.0f32;
        st.platt_bb2 = 0.50f32 * self.global_platt_bb2 + 0.50f32 * 1.50f32;
        st.conf_bias = st.platt_b0;
        st.conf_bias_pg = st.platt_bpg;
        st.conf_bias_b2 = st.platt_bb2;
        self.slot_spec[hfd_s] = st.clone();
        if !preserve_active {
            self.platt_a0 = st.platt_a0;
            self.platt_b0 = st.platt_b0;
            self.platt_a1 = st.platt_a1;
            self.platt_b1 = st.platt_b1;
            self.platt_apg = st.platt_apg;
            self.platt_bpg = st.platt_bpg;
            self.platt_ab2 = st.platt_ab2;
            self.platt_bb2 = st.platt_bb2;
            self.platt_obs = 0;
            self.platt_steps = 0;
            self.conf_bias = self.platt_b0;
            self.conf_bias_pg = self.platt_bpg;
            self.conf_bias_b2 = self.platt_bb2;
            self.last_acc = 0;
            self.dspark_blocks = 1;
            self.sam_dv_cap = 12;
            self.ema_pos_acc = NEUTRAL_EMA_POS_ACC;
            self.ema_pos_obs = 0;
        }
        Ok(())
    }

    pub fn set_pos_synced(&mut self, pos: usize, ctx_row: usize, comm: &mut Tp2Comm) -> Result<()> {
        self.set_pos_synced_preserve(pos, ctx_row, false, comm)
    }

    pub fn set_pos_synced_preserve(&mut self, pos: usize, ctx_row: usize, preserve_spec: bool, comm: &mut Tp2Comm) -> Result<()> {
        comm.broadcast_cmd_u32s(3u32, &[pos as u32, ctx_row as u32])?;
        self.pos = pos;
        if let Some(ref mut mtp) = self.mtp {
            mtp.last_ctx_row = ctx_row;
        }
        if pos == 0 {
            let hfd_s = self.kv_raw_base / SW_SLOT_RING;
            self.reset_only_slot_spec_state_synced(hfd_s, preserve_spec, comm)?;
        }
        Ok(())
    }

    unsafe fn enqueue_attn_half_multi(
        &self,
        l: usize,
        m: usize,
        slot_ctx: usize,
        dsa_mode: usize,
        prev_mix: Option<(*const c_void, *const c_void)>,
        branch_dst: *mut c_void,
        comm: &Tp2Comm,
        rope_precomputed: bool,
        stream: CudaStream,
    ) {
        self.enqueue_attn_half_multi_off(l, m, 0, slot_ctx, dsa_mode, prev_mix, branch_dst, comm, rope_precomputed, true, stream);
    }

    unsafe fn enqueue_attn_half_multi_off(
        &self,
        l: usize,
        m: usize,
        row_off: usize,
        slot_ctx: usize,
        dsa_mode: usize,
        prev_mix: Option<(*const c_void, *const c_void)>,
        branch_dst: *mut c_void,
        comm: &Tp2Comm,
        rope_precomputed: bool,
        allow_shard_dsa: bool,
        stream: CudaStream,
    ) {
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size;
        let mi = m as i32;
        let n_heads_local = tc.num_attention_heads / self.world;
        let attn_scale = 1.0f32 / (tc.head_dim as f32).sqrt();
        let streams_ptr = (self.d_streams.ptr as *mut u8).add(row_off * 4 * d * 2) as *mut c_void;
        let normed_ptr = (self.d_normed.ptr as *mut u8).add(row_off * d * 2) as *mut c_void;
        let h_coeff_ptr = (self.d_h_coeff.ptr as *mut u8).add(row_off * 24 * 4) as *mut c_void;
        let pre_a_ptr = (self.d_pre_a.ptr as *mut u8).add(row_off * 4 * 4) as *mut c_void;
        let pre_b_ptr = (self.d_pre_b.ptr as *mut u8).add(row_off * 4 * 4) as *mut c_void;
        let d_bases = (self.d_multi_bases.ptr as *const i32).add(row_off);
        let d_pos = (self.d_multi_pos.ptr as *const i32).add(row_off);
        let lw = &self.layers[l];
        let has_engram = self.engram_layers.iter().any(|e| e.layer_id == l);
        let fuse_attn_i8 = prev_mix.is_some()
            && mi <= 48
            && (d & 31) == 0
            && l > 0
            && !has_engram
            && lw.wq_a.is_mxfp8()
            && use_i4_for(&lw.wq_a)
            && lw.wkv.is_mxfp8()
            && use_i4_for(&lw.wkv);
        if let Some((b_self_p, b_peer_p)) = prev_mix {
            if fuse_attn_i8 {
                cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_i8(
                    streams_ptr,
                    b_self_p,
                    b_peer_p,
                    h_coeff_ptr as *const f32,
                    pre_b_ptr,
                    lw.attn_norm.ptr,
                    normed_ptr,
                    pre_a_ptr,
                    mi,
                    d as i32,
                    tc.hc_sinkhorn_iters as i32,
                    tc.rms_norm_eps,
                    tc.hc_eps,
                    stream,
                    stream,
                );
            } else {
                cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(
                    streams_ptr,
                    b_self_p,
                    b_peer_p,
                    h_coeff_ptr as *const f32,
                    pre_b_ptr,
                    lw.attn_norm.ptr,
                    normed_ptr,
                    mi,
                    d as i32,
                    tc.hc_sinkhorn_iters as i32,
                    tc.rms_norm_eps,
                    tc.hc_eps,
                    stream,
                );
            }
        }
        let is_comp = tc.compress_ratios.get(l).copied().unwrap_or(0) > 0;
        let (r_theta, r_orig) = if is_comp {
            (tc.compress_rope_theta, tc.rope_scaling.original_max_position_embeddings as i32)
        } else {
            (tc.rope_theta, 0)
        };
        let cs_idx_opt = self.comp_slots.iter().position(|s| s.layer_id == l);
        let mut comp_kv_precomputed = false;
        let mut comp_gate_precomputed = false;
        let aux = self.aux_stream.stream;
        if l > 0 && !has_engram {
            let dual_ok = self.qkv_a_dual_proj_prequant(normed_ptr, lw, self.d_q_lora.ptr, self.d_kv.ptr, mi, fuse_attn_i8, stream);
            self.aux_stream.fork(stream);
            if let Some(ref mtp) = self.mtp {
                if let Some(slot) = tap_slot_before_layer(l, &tc.dspark_target_layer_ids) {
                    let tap_dst = (mtp.d_taps_f16.ptr as *mut u8).add(row_off * 3 * d * 2) as *mut c_void;
                    cuda_ops::rad_cuda_mhc_collapse_mean_to_f16(
                        streams_ptr,
                        tap_dst,
                        mi,
                        d as i32,
                        (3 * d) as i32,
                        (slot * d) as i32,
                        aux,
                    );
                }
            }
            if fuse_attn_i8 {
                cuda_ops::rad_cuda_mhc_coeff_proj_rsqrt_ready(
                    streams_ptr,
                    lw.hc_attn_fn.ptr,
                    self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8),
                    lw.hc_attn_fn_sc.ptr,
                    lw.hc_attn_base.ptr,
                    lw.hc_attn_scale.ptr,
                    h_coeff_ptr,
                    pre_a_ptr,
                    mi,
                    d as i32,
                    tc.rms_norm_eps,
                    tc.hc_eps,
                    aux,
                );
            } else {
                cuda_ops::rad_cuda_mhc_coeff_proj_only(
                    streams_ptr,
                    lw.hc_attn_fn.ptr,
                    self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8),
                    lw.hc_attn_fn_sc.ptr,
                    lw.hc_attn_base.ptr,
                    lw.hc_attn_scale.ptr,
                    h_coeff_ptr,
                    pre_a_ptr,
                    mi,
                    d as i32,
                    tc.rms_norm_eps,
                    tc.hc_eps,
                    aux,
                );
            }
            if !dual_ok {
                self.exl3_proj_aux(normed_ptr, &lw.wkv, self.d_kv.ptr, mi, 0, aux);
            }
            cuda_ops::rad_cuda_kv_norm_rope_scatter_multi_f16(
                self.d_kv.ptr,
                lw.kv_norm.ptr,
                self.kv_caches[l].k_cache.ptr,
                mi,
                d_bases,
                d_pos,
                slot_ctx as i32,
                Self::layer_sw_ring(l) as i32,
                tc.head_dim as i32,
                tc.qk_rope_head_dim as i32,
                r_theta,
                r_orig,
                tc.rms_norm_eps,
                aux,
            );
            if !dual_ok {
                self.exl3_proj(normed_ptr, &lw.wq_a, self.d_q_lora.ptr, mi, 0, stream);
            }
            if fuse_attn_i8 && dual_ok {
                if let Some(cs_idx) = cs_idx_opt {
                    let cw_kv = &self.comp_slots[cs_idx].weights.wkv;
                    if mi <= 48
                        && cw_kv.is_mxfp8()
                        && cw_kv.k == d
                        && (cw_kv.k & 127) == 0
                        && (cw_kv.n & 7) == 0
                        && use_i4_for(cw_kv)
                    {
                        if let (Some(ref wi4), Some(ref si4), Some(ref ri4)) = (&cw_kv.i4_w, &cw_kv.i4_s, &cw_kv.i4_r) {
                            cuda_ops::rad_cuda_janght_mxfp8_gemm_prequant_i8_f16(
                                wi4.ptr,
                                si4.ptr,
                                ri4.ptr,
                                std::ptr::null(),
                                self.d_kv_normed.ptr,
                                mi,
                                cw_kv.k as i32,
                                cw_kv.n as i32,
                                0,
                                0.0f32,
                                stream,
                            );
                            comp_kv_precomputed = true;
                        }
                    }
                    if self.comp_slots[cs_idx].weights.ratio > 1 {
                        if let Some(ref wg) = self.comp_slots[cs_idx].weights.wgate {
                            if mi <= 48
                                && wg.is_mxfp8()
                                && wg.k == d
                                && (wg.k & 127) == 0
                                && (wg.n & 7) == 0
                                && use_i4_for(wg)
                            {
                                if let (Some(ref wi4), Some(ref si4), Some(ref ri4)) = (&wg.i4_w, &wg.i4_s, &wg.i4_r) {
                                    cuda_ops::rad_cuda_janght_mxfp8_gemm_prequant_i8_f16(
                                        wi4.ptr,
                                        si4.ptr,
                                        ri4.ptr,
                                        std::ptr::null(),
                                        self.d_kv_aux.ptr,
                                        mi,
                                        wg.k as i32,
                                        wg.n as i32,
                                        0,
                                        0.0f32,
                                        stream,
                                    );
                                    comp_gate_precomputed = true;
                                }
                            }
                        }
                    }
                }
            }
            self.q_norm_and_proj_rope(
                self.d_q_lora.ptr,
                lw.q_norm.ptr,
                &lw.wq_b,
                self.ptr_q(),
                mi,
                n_heads_local as i32,
                0,
                std::ptr::null(),
                d_pos,
                r_theta,
                r_orig,
                false,
                rope_precomputed,
                stream,
            );
            self.aux_stream.join(stream);
        } else {
            if let Some(ref mtp) = self.mtp {
                if let Some(slot) = tap_slot_before_layer(l, &tc.dspark_target_layer_ids) {
                    let tap_dst = (mtp.d_taps_f16.ptr as *mut u8).add(row_off * 3 * d * 2) as *mut c_void;
                    cuda_ops::rad_cuda_mhc_collapse_mean_to_f16(
                        streams_ptr,
                        tap_dst,
                        mi,
                        d as i32,
                        (3 * d) as i32,
                        (slot * d) as i32,
                        stream,
                    );
                }
            }
            let prev_pre = if l == 0 { std::ptr::null() } else { pre_b_ptr as *const c_void };
            cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(
                streams_ptr,
                lw.hc_attn_fn.ptr,
                self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8),
                lw.hc_attn_fn_sc.ptr,
                lw.hc_attn_base.ptr,
                lw.hc_attn_scale.ptr,
                prev_pre,
                lw.attn_norm.ptr,
                h_coeff_ptr,
                pre_a_ptr,
                normed_ptr,
                mi,
                d as i32,
                tc.rms_norm_eps,
                tc.hc_eps,
                stream,
            );
            let dual_ok = self.qkv_a_dual_proj(normed_ptr, lw, self.d_q_lora.ptr, self.d_kv.ptr, mi, stream);
            self.aux_stream.fork(stream);
            if !dual_ok {
                self.exl3_proj_aux(normed_ptr, &lw.wkv, self.d_kv.ptr, mi, 0, aux);
            }
            cuda_ops::rad_cuda_kv_norm_rope_scatter_multi_f16(
                self.d_kv.ptr,
                lw.kv_norm.ptr,
                self.kv_caches[l].k_cache.ptr,
                mi,
                d_bases,
                d_pos,
                slot_ctx as i32,
                Self::layer_sw_ring(l) as i32,
                tc.head_dim as i32,
                tc.qk_rope_head_dim as i32,
                r_theta,
                r_orig,
                tc.rms_norm_eps,
                aux,
            );
            if !dual_ok {
                self.exl3_proj(normed_ptr, &lw.wq_a, self.d_q_lora.ptr, mi, 0, stream);
            }
            self.q_norm_and_proj_rope(
                self.d_q_lora.ptr,
                lw.q_norm.ptr,
                &lw.wq_b,
                self.ptr_q(),
                mi,
                n_heads_local as i32,
                0,
                std::ptr::null(),
                d_pos,
                r_theta,
                r_orig,
                false,
                rope_precomputed,
                stream,
            );
            self.aux_stream.join(stream);
        }
        let q_i8_valid = mi > 0
            && mi <= 48
            && tc.head_dim == 512
            && tc.qk_rope_head_dim == 64
            && lw.wq_b.is_mxfp8()
            && (lw.wq_b.k & 127) == 0
            && (lw.wq_b.n & 7) == 0
            && use_i4_for(&lw.wq_b)
            && lw.wq_b.i4_w.is_some()
            && lw.wq_b.i4_s.is_some()
            && lw.wq_b.i4_r.is_some();
        let sink_ptr = (lw.attn_sink.ptr as *const f32).add(self.rank * n_heads_local);
        let sw = tc.sliding_window as i32;
        let (comp_ptr, comp_ratio) = if is_comp {
            if let Some(cs) = self.comp_slots.iter().rfind(|s| s.layer_id <= l) {
                (cs.comp_kv.ptr as *const c_void, cs.weights.ratio as i32)
            } else {
                (std::ptr::null(), 0)
            }
        } else {
            (std::ptr::null(), 0)
        };
        let need_idx_k = is_comp && !comp_ptr.is_null() && !self.idx_slots.is_empty() && tc.index_topk > 0;
        let need_idx_score = need_idx_k && ((comp_ratio == 1 && dsa_mode >= 1) || (comp_ratio == 2 && dsa_mode >= 2));
        let is_idx_opt = if need_idx_k {
            self.idx_slots.iter().position(|s| s.layer_id == l)
        } else {
            None
        };
        let idx_k_ptr_opt = if need_idx_score && is_idx_opt.is_some() {
            self.idx_slots
                .iter()
                .rfind(|s| s.layer_id <= l && s.k_cache.is_some())
                .and_then(|s| s.k_cache.as_ref())
                .map(|b| b.ptr as *const c_void)
        } else {
            None
        };
        let shard_dsa = allow_shard_dsa
            && self.world == 2
            && m >= 4
            && comm.rdma_ring_active()
            && ((m + 1) / 2) * tc.index_topk * 4 <= 524288;
        let h0 = (m + 1) / 2;
        let h1 = m - h0;
        let (r_beg, r_cnt) = if shard_dsa {
            if self.rank == 0 { (0usize, h0) } else { (h0, h1) }
        } else {
            (0usize, m)
        };
        let q_row_bytes = tc.index_n_heads * tc.index_head_dim * 2;
        let w_row_bytes = tc.index_n_heads * 4;
        let topk_row_bytes = tc.index_topk * 4;
        let mut idx_q_precomputed = false;
        if let (Some(is_idx), Some(_)) = (is_idx_opt, idx_k_ptr_opt) {
            let islot = &self.idx_slots[is_idx];
            if q_i8_valid
                && r_cnt > 0
                && islot.weights.wq_b.is_mxfp8()
                && islot.weights.wq_b.k == lw.wq_b.k
                && (islot.weights.wq_b.n & 7) == 0
                && use_i4_for(&islot.weights.wq_b)
            {
                if let (Some(ref wi4), Some(ref si4), Some(ref ri4)) =
                    (&islot.weights.wq_b.i4_w, &islot.weights.wq_b.i4_s, &islot.weights.wq_b.i4_r)
                {
                    let iq_sub = (self.d_idx_q.ptr as *mut u8).add(r_beg * q_row_bytes) as *mut c_void;
                    cuda_ops::rad_cuda_janght_mxfp8_gemm_prequant_i8_rowoff_f16(
                        wi4.ptr,
                        si4.ptr,
                        ri4.ptr,
                        std::ptr::null(),
                        iq_sub,
                        r_beg as i32,
                        r_cnt as i32,
                        islot.weights.wq_b.k as i32,
                        islot.weights.wq_b.n as i32,
                        0,
                        0.0f32,
                        stream,
                    );
                    idx_q_precomputed = true;
                }
            }
        }
        if let Some(cs_idx) = cs_idx_opt {
            let ratio = self.comp_slots[cs_idx].weights.ratio;
            let cw_kv = &self.comp_slots[cs_idx].weights.wkv;
            let mut wkv_quantized_i8 = false;
            let comp_kv_src: *const c_void = if comp_kv_precomputed {
                self.d_kv_normed.ptr as *const c_void
            } else {
                wkv_quantized_i8 = mi <= 48
                    && cw_kv.is_mxfp8()
                    && (cw_kv.k & 127) == 0
                    && (cw_kv.n & 7) == 0
                    && use_i4_for(cw_kv)
                    && cw_kv.i4_w.is_some()
                    && cw_kv.i4_s.is_some()
                    && cw_kv.i4_r.is_some();
                self.exl3_proj(normed_ptr, cw_kv, self.d_kv.ptr, mi, 0, stream);
                self.d_kv.ptr as *const c_void
            };
            if ratio == 1 {
                cuda_ops::rad_cuda_kv_norm_rope_scatter_multi_f16(
                    comp_kv_src,
                    self.comp_slots[cs_idx].weights.norm.ptr,
                    self.comp_slots[cs_idx].comp_kv.ptr,
                    mi,
                    d_bases,
                    d_pos,
                    slot_ctx as i32,
                    slot_ctx as i32,
                    tc.head_dim as i32,
                    tc.qk_rope_head_dim as i32,
                    r_theta,
                    r_orig,
                    tc.rms_norm_eps,
                    stream,
                );
            } else if let (Some(ref rk), Some(ref wg), Some(ref rg)) = (&self.comp_slots[cs_idx].raw_kv, &self.comp_slots[cs_idx].weights.wgate, &self.comp_slots[cs_idx].raw_gate) {
                let comp_gate_src: *const c_void = if comp_gate_precomputed {
                    self.d_kv_aux.ptr as *const c_void
                } else if wkv_quantized_i8
                    && mi <= 48
                    && wg.is_mxfp8()
                    && wg.k == cw_kv.k
                    && (wg.n & 7) == 0
                    && use_i4_for(wg)
                {
                    if let (Some(ref wi4), Some(ref si4), Some(ref ri4)) = (&wg.i4_w, &wg.i4_s, &wg.i4_r) {
                        cuda_ops::rad_cuda_janght_mxfp8_gemm_prequant_i8_f16(
                            wi4.ptr,
                            si4.ptr,
                            ri4.ptr,
                            std::ptr::null(),
                            self.d_kv_aux.ptr,
                            mi,
                            wg.k as i32,
                            wg.n as i32,
                            0,
                            0.0f32,
                            stream,
                        );
                        self.d_kv_aux.ptr as *const c_void
                    } else {
                        self.exl3_proj(normed_ptr, wg, self.d_kv_aux.ptr, mi, 0, stream);
                        self.d_kv_aux.ptr as *const c_void
                    }
                } else {
                    self.exl3_proj(normed_ptr, wg, self.d_kv_aux.ptr, mi, 0, stream);
                    self.d_kv_aux.ptr as *const c_void
                };
                if m <= COMP_RAW_RING - 16 {
                    cuda_ops::rad_cuda_kv_scatter_multi_f16(
                        comp_kv_src,
                        rk.ptr,
                        mi,
                        d_bases,
                        d_pos,
                        slot_ctx as i32,
                        COMP_RAW_RING as i32,
                        tc.head_dim as i32,
                        stream,
                    );
                    cuda_ops::rad_cuda_kv_scatter_multi_f16(
                        comp_gate_src,
                        rg.ptr,
                        mi,
                        d_bases,
                        d_pos,
                        slot_ctx as i32,
                        COMP_RAW_RING as i32,
                        tc.head_dim as i32,
                        stream,
                    );
                    cuda_ops::rad_cuda_csa2_compress_pair_multi_f16(
                        rk.ptr,
                        rg.ptr,
                        self.comp_slots[cs_idx].weights.norm.ptr,
                        self.comp_slots[cs_idx].comp_kv.ptr,
                        mi,
                        d_bases,
                        d_pos,
                        slot_ctx as i32,
                        COMP_RAW_RING as i32,
                        tc.head_dim as i32,
                        tc.qk_rope_head_dim as i32,
                        r_theta,
                        r_orig,
                        tc.rms_norm_eps,
                        stream,
                    );
                } else {
                    let row_bytes = tc.head_dim * 2;
                    let mut r0 = 0usize;
                    while r0 < m {
                        let sub = (m - r0).min(128);
                        let sub_i = sub as i32;
                        let kv_sub = (comp_kv_src as *const u8).add(r0 * row_bytes) as *const c_void;
                        let g_sub = (comp_gate_src as *const u8).add(r0 * row_bytes) as *const c_void;
                        let b_sub = d_bases.add(r0);
                        let p_sub = d_pos.add(r0);
                        cuda_ops::rad_cuda_kv_scatter_multi_f16(
                            kv_sub,
                            rk.ptr,
                            sub_i,
                            b_sub,
                            p_sub,
                            slot_ctx as i32,
                            COMP_RAW_RING as i32,
                            tc.head_dim as i32,
                            stream,
                        );
                        cuda_ops::rad_cuda_kv_scatter_multi_f16(
                            g_sub,
                            rg.ptr,
                            sub_i,
                            b_sub,
                            p_sub,
                            slot_ctx as i32,
                            COMP_RAW_RING as i32,
                            tc.head_dim as i32,
                            stream,
                        );
                        cuda_ops::rad_cuda_csa2_compress_pair_multi_f16(
                            rk.ptr,
                            rg.ptr,
                            self.comp_slots[cs_idx].weights.norm.ptr,
                            self.comp_slots[cs_idx].comp_kv.ptr,
                            sub_i,
                            b_sub,
                            p_sub,
                            slot_ctx as i32,
                            COMP_RAW_RING as i32,
                            tc.head_dim as i32,
                            tc.qk_rope_head_dim as i32,
                            r_theta,
                            r_orig,
                            tc.rms_norm_eps,
                            stream,
                        );
                        r0 += sub;
                    }
                }
            }
        }
        if let Some(is_idx) = is_idx_opt {
            let islot = &self.idx_slots[is_idx];
            let has_wk = matches!(
                (&islot.weights.wk, &islot.weights.k_norm, &islot.k_cache),
                (Some(_), Some(_), Some(_))
            );
            let overlap_wk = has_wk && idx_k_ptr_opt.is_some();
            if overlap_wk {
                self.aux_stream.fork(stream);
                if let (Some(ref wk), Some(ref k_norm), Some(ref kc)) = (&islot.weights.wk, &islot.weights.k_norm, &islot.k_cache) {
                    cuda_ops::rad_cuda_idx_gather_comp_multi_f16(
                        comp_ptr,
                        self.d_kv_aux.ptr,
                        d_bases,
                        d_pos,
                        mi,
                        comp_ratio,
                        slot_ctx as i32,
                        aux,
                    );
                    self.exl3_proj_aux(self.d_kv_aux.ptr, wk, self.d_idx_k_tmp.ptr, mi, 0, aux);
                    cuda_ops::rad_cuda_idx_k_norm_rope_scatter_multi_f16(
                        self.d_idx_k_tmp.ptr,
                        k_norm.ptr,
                        kc.ptr,
                        d_bases,
                        d_pos,
                        mi,
                        comp_ratio,
                        slot_ctx as i32,
                        tc.qk_rope_head_dim as i32,
                        r_theta,
                        r_orig,
                        tc.rms_norm_eps,
                        aux,
                    );
                }
            } else if let (Some(ref wk), Some(ref k_norm), Some(ref kc)) = (&islot.weights.wk, &islot.weights.k_norm, &islot.k_cache) {
                cuda_ops::rad_cuda_idx_gather_comp_multi_f16(
                    comp_ptr,
                    self.d_kv_aux.ptr,
                    d_bases,
                    d_pos,
                    mi,
                    comp_ratio,
                    slot_ctx as i32,
                    stream,
                );
                self.exl3_proj(self.d_kv_aux.ptr, wk, self.d_idx_k_tmp.ptr, mi, 0, stream);
                cuda_ops::rad_cuda_idx_k_norm_rope_scatter_multi_f16(
                    self.d_idx_k_tmp.ptr,
                    k_norm.ptr,
                    kc.ptr,
                    d_bases,
                    d_pos,
                    mi,
                    comp_ratio,
                    slot_ctx as i32,
                    tc.qk_rope_head_dim as i32,
                    r_theta,
                    r_orig,
                    tc.rms_norm_eps,
                    stream,
                );
            }
            if let Some(k_ptr) = idx_k_ptr_opt {
                let ql_sub = (self.d_q_lora.ptr as *const u8).add(r_beg * tc.q_lora_rank * 2) as *const c_void;
                let iq_sub = (self.d_idx_q.ptr as *mut u8).add(r_beg * q_row_bytes) as *mut c_void;
                let np_sub = (normed_ptr as *const u8).add(r_beg * d * 2) as *const c_void;
                let iw_sub = (self.d_idx_w.ptr as *mut u8).add(r_beg * w_row_bytes) as *mut c_void;
                if !idx_q_precomputed {
                    self.q_norm_and_proj(ql_sub, lw.q_norm.ptr, &islot.weights.wq_b, iq_sub, r_cnt as i32, stream);
                }
                cuda_ops::rad_cuda_rope_yarn_multi_f16(
                    iq_sub,
                    std::ptr::null_mut(),
                    r_cnt as i32,
                    tc.index_n_heads as i32,
                    0,
                    tc.index_head_dim as i32,
                    tc.qk_rope_head_dim as i32,
                    d_pos.add(r_beg),
                    r_theta,
                    r_orig,
                    1.0f32,
                    stream,
                );
                cuda_ops::rad_cuda_idx_weights_proj_f16(
                    np_sub,
                    islot.weights.weights_proj.ptr,
                    iw_sub,
                    r_cnt as i32,
                    tc.index_n_heads as i32,
                    d as i32,
                    stream,
                );
                if overlap_wk {
                    self.aux_stream.join(stream);
                }
                let idx_score_stride = ((slot_ctx / (comp_ratio as usize).max(1)) + 63) & !63;
                let max_idx_rows = ((16 * self.max_ctx) / idx_score_stride.max(1)).max(1);
                let cand_topk = tc.candidate_topk_blocks as i32;
                let cand_row_bytes = tc.candidate_topk_blocks * 4;
                let cand_base_ptr = self
                    .d_idx_cand_blks
                    .as_ref()
                    .map(|b| (b.ptr as *mut u8).add(row_off * cand_row_bytes) as *mut i32)
                    .unwrap_or(std::ptr::null_mut());
                let cand_ok = !cand_base_ptr.is_null() && cand_topk > 0 && comp_ratio == 1 && m <= MAX_DEC_PREFILL;
                let cand_mode = if !cand_ok {
                    0i32
                } else if l == tc.candidate_source_layer_id {
                    1i32
                } else if l > tc.candidate_source_layer_id {
                    2i32
                } else {
                    0i32
                };
                if shard_dsa {
                    let topk_dst = (self.d_idx_topk.ptr as *mut u8).add(r_beg * topk_row_bytes) as *mut c_void;
                    let mut off = 0usize;
                    while off < r_cnt {
                        let nr = (r_cnt - off).min(max_idx_rows);
                        let q_sub = (self.d_idx_q.ptr as *const u8).add((r_beg + off) * q_row_bytes) as *const c_void;
                        let w_sub = (self.d_idx_w.ptr as *const u8).add((r_beg + off) * w_row_bytes) as *const f32;
                        let topk_sub = (self.d_idx_topk.ptr as *mut u8).add((r_beg + off) * topk_row_bytes) as *mut i32;
                        let cand_sub = if cand_ok {
                            (cand_base_ptr as *mut u8).add((r_beg + off) * cand_row_bytes) as *mut i32
                        } else {
                            std::ptr::null_mut()
                        };
                        cuda_ops::rad_cuda_idx_score_topk512_cand_multi_f16(
                            q_sub,
                            k_ptr,
                            w_sub,
                            self.d_idx_scores.ptr as *mut f32,
                            topk_sub,
                            cand_sub,
                            d_bases.add(r_beg + off),
                            d_pos.add(r_beg + off),
                            nr as i32,
                            slot_ctx as i32,
                            comp_ratio,
                            tc.index_topk as i32,
                            cand_mode,
                            cand_topk,
                            stream,
                        );
                        off += nr;
                    }
                    let big_bytes = h0 * topk_row_bytes;
                    let src_p = topk_dst as *const c_void;
                    let peer_beg = if self.rank == 0 { h0 } else { 0usize };
                    let dst_p = (self.d_idx_topk.ptr as *mut u8).add(peer_beg * topk_row_bytes) as *mut c_void;
                    comm.rdma_ring_exchange_inline(src_p, dst_p, big_bytes, stream);
                } else {
                    let mut off = 0usize;
                    while off < m {
                        let nr = (m - off).min(max_idx_rows);
                        let q_sub = (self.d_idx_q.ptr as *const u8).add(off * q_row_bytes) as *const c_void;
                        let w_sub = (self.d_idx_w.ptr as *const u8).add(off * w_row_bytes) as *const f32;
                        let topk_sub = (self.d_idx_topk.ptr as *mut u8).add(off * topk_row_bytes) as *mut i32;
                        let cand_sub = if cand_ok {
                            (cand_base_ptr as *mut u8).add(off * cand_row_bytes) as *mut i32
                        } else {
                            std::ptr::null_mut()
                        };
                        cuda_ops::rad_cuda_idx_score_topk512_cand_multi_f16(
                            q_sub,
                            k_ptr,
                            w_sub,
                            self.d_idx_scores.ptr as *mut f32,
                            topk_sub,
                            cand_sub,
                            d_bases.add(off),
                            d_pos.add(off),
                            nr as i32,
                            slot_ctx as i32,
                            comp_ratio,
                            tc.index_topk as i32,
                            cand_mode,
                            cand_topk,
                            stream,
                        );
                        off += nr;
                    }
                }
            }
        }
        if need_idx_score {
            cuda_ops::rad_cuda_mqa_attn_sink_sparse_multi_f16(
                self.ptr_q(),
                self.kv_caches[l].k_cache.ptr,
                comp_ptr,
                self.d_idx_topk.ptr as *const i32,
                sink_ptr,
                self.ptr_attn_out(),
                mi,
                n_heads_local as i32,
                d_bases,
                d_pos,
                slot_ctx as i32,
                Self::layer_sw_ring(l) as i32,
                sw,
                comp_ratio,
                tc.index_topk as i32,
                attn_scale,
                tc.qk_rope_head_dim as i32,
                r_theta,
                r_orig,
                stream,
            );
        } else {
            cuda_ops::rad_cuda_mqa_attn_sink_causal_multi_f16(
                self.ptr_q(),
                self.kv_caches[l].k_cache.ptr,
                comp_ptr,
                sink_ptr,
                self.ptr_attn_out(),
                mi,
                n_heads_local as i32,
                d_bases,
                d_pos,
                slot_ctx as i32,
                Self::layer_sw_ring(l) as i32,
                sw,
                comp_ratio,
                attn_scale,
                tc.qk_rope_head_dim as i32,
                r_theta,
                r_orig,
                stream,
            );
        }
        self.enqueue_wo_proj(l, m, branch_dst, stream);
    }

    unsafe fn enqueue_update_mtp_multi_aux(&self, mtp: &DsparkMtp, mi: i32, slot_ctx: i32, aux: CudaStream) {
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size;
        let d_bases = self.d_multi_bases.ptr as *const i32;
        let d_pos = self.d_multi_pos.ptr as *const i32;
        self.exl3_proj_aux(mtp.d_taps_f16.ptr, &mtp.main_proj, mtp.d_main_proj.ptr, mi, 0, aux);
        cuda_ops::rad_cuda_rms_norm_bf16w_f16(mtp.d_main_proj.ptr, mtp.main_norm.ptr, mtp.d_main_x.ptr, mi, d as i32, tc.rms_norm_eps, aux);
        for ml in 0..mtp.layers.len() {
            let mlw = &mtp.layers[ml];
            self.exl3_proj_aux(mtp.d_main_x.ptr, &mlw.wkv, self.d_kv_aux.ptr, mi, 0, aux);
            cuda_ops::rad_cuda_kv_norm_rope_scatter_multi_f16(
                self.d_kv_aux.ptr,
                mlw.kv_norm.ptr,
                mtp.kv_caches[ml].k_cache.ptr,
                mi,
                d_bases,
                d_pos,
                slot_ctx,
                SW_DEC_SLOT_RING as i32,
                tc.head_dim as i32,
                tc.qk_rope_head_dim as i32,
                tc.rope_theta,
                0,
                tc.rms_norm_eps,
                aux,
            );
        }
    }

    pub(crate) fn capture_mega_multi_graph(
        &mut self,
        dsa_mode: usize,
        m: usize,
        slot_ctx: usize,
        comm: &Tp2Comm,
    ) -> Result<()> {
        let mkey = (dsa_mode, m, slot_ctx);
        if self.mega_multi_graphs.contains_key(&mkey) {
            return Ok(());
        }
        let Some((rs0, rr0)) = comm.rdma_ptrs_slot(0) else {
            return Ok(());
        };
        let Some((rs1, rr1)) = comm.rdma_ptrs_slot(1) else {
            return Ok(());
        };
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size;
        let mi = m as i32;
        let n_layers = self.layers.len();
        let segs = self.ring_engram_segments(n_layers);
        let n_bytes = m * d * 2;
        let branch_dst0 = rs0;
        let branch_dst1 = rs1;
        let d_pos_ptr = self.d_multi_pos.ptr as *const i32;
        let use_hoisted_rope = crate::engine::hoist_rope_cs_enabled()
            && m <= 48
            && tc.head_dim == 512
            && tc.qk_rope_head_dim == 64
            && tc.rope_scaling.original_max_position_embeddings > 0;
        static DBO_MIN_M: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let dbo_min_m = *DBO_MIN_M.get_or_init(|| {
            if std::env::var("RAD_DBO").map(|v| v == "1" || v.to_lowercase() == "true").unwrap_or(false) {
                std::env::var("RAD_DBO_MIN_M")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(16)
            } else {
                usize::MAX
            }
        });
        let use_dbo = self.world == 2
            && m >= dbo_min_m
            && m <= 48
            && (m & 1) == 0
            && !self.dbo_ev_a_ready.0.is_null()
            && !self.dbo_ev_b_ready.0.is_null()
            && !self.dbo_ev_a_done.0.is_null()
            && !self.dbo_ev_b_done.0.is_null();
        let mut g_segs = Vec::with_capacity(segs.len());
        for (si, &(s_beg, s_end, _)) in segs.iter().enumerate() {
            let is_last = si + 1 == segs.len();
            let g = unsafe {
                CudaCapturedGraph::capture(|gs| {
                    if use_dbo {
                        let m_a = m / 2;
                        let m_b = m - m_a;
                        let mi_a = m_a as i32;
                        let mi_b = m_b as i32;
                        let n_bytes_a = m_a * d * 2;
                        let n_bytes_b = m_b * d * 2;
                        let cs = self.comm_stream.stream;
                        let ev_a_rdy = self.dbo_ev_a_ready.0;
                        let ev_b_rdy = self.dbo_ev_b_ready.0;
                        let ev_a_dn = self.dbo_ev_a_done.0;
                        let ev_b_dn = self.dbo_ev_b_done.0;
                        let mut a_inflight = false;
                        let mut b_inflight = false;
                        for l in s_beg..s_end {
                            let eng_opt = self.engram_layers.iter().position(|e| e.layer_id == l);
                            if let Some(e_idx) = eng_opt {
                                if a_inflight {
                                    cuda_ops::rad_cuda_stream_wait_event(gs, ev_a_dn);
                                    a_inflight = false;
                                }
                                if b_inflight {
                                    cuda_ops::rad_cuda_stream_wait_event(gs, ev_b_dn);
                                    b_inflight = false;
                                }
                                if l > 0 {
                                    let str_b = (self.d_streams.ptr as *mut u8).add(m_a * 4 * d * 2) as *mut c_void;
                                    let hc_b = (self.d_h_coeff.ptr as *const u8).add(m_a * 24 * 4) as *const f32;
                                    cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(
                                        self.d_streams.ptr,
                                        rs0 as *const c_void,
                                        rr0 as *const c_void,
                                        self.d_h_coeff.ptr as *const f32,
                                        mi_a,
                                        d as i32,
                                        tc.hc_sinkhorn_iters as i32,
                                        tc.hc_eps,
                                        gs,
                                    );
                                    cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(
                                        str_b,
                                        rs1 as *const c_void,
                                        rr1 as *const c_void,
                                        hc_b,
                                        mi_b,
                                        d as i32,
                                        tc.hc_sinkhorn_iters as i32,
                                        tc.hc_eps,
                                        gs,
                                    );
                                }
                                self.enqueue_engram_wkv_gate_from(e_idx, self.h_engram_stage[e_idx].ptr, m, comm, true, gs);
                            }
                            let has_prev = l > 0 && eng_opt.is_none();
                            if a_inflight {
                                cuda_ops::rad_cuda_stream_wait_event(gs, ev_a_dn);
                            }
                            let prev_a = if has_prev { Some((rs0 as *const c_void, rr0 as *const c_void)) } else { None };
                            self.enqueue_attn_half_multi_off(l, m_a, 0, slot_ctx, dsa_mode, prev_a, rs0, comm, false, false, gs);
                            cuda_ops::rad_cuda_event_record(ev_a_rdy, gs);
                            cuda_ops::rad_cuda_stream_wait_event(cs, ev_a_rdy);
                            comm.rdma_ring_enqueue(0, n_bytes_a, cs);
                            cuda_ops::rad_cuda_event_record(ev_a_dn, cs);

                            if b_inflight {
                                cuda_ops::rad_cuda_stream_wait_event(gs, ev_b_dn);
                            }
                            let prev_b = if has_prev { Some((rs1 as *const c_void, rr1 as *const c_void)) } else { None };
                            self.enqueue_attn_half_multi_off(l, m_b, m_a, slot_ctx, dsa_mode, prev_b, rs1, comm, false, false, gs);
                            cuda_ops::rad_cuda_event_record(ev_b_rdy, gs);
                            cuda_ops::rad_cuda_stream_wait_event(cs, ev_b_rdy);
                            comm.rdma_ring_enqueue(1, n_bytes_b, cs);
                            cuda_ops::rad_cuda_event_record(ev_b_dn, cs);

                            cuda_ops::rad_cuda_stream_wait_event(gs, ev_a_dn);
                            self.enqueue_ffn_half_off(l, mi_a, rs0 as *const c_void, rr0 as *const c_void, rs0, 0, gs);
                            cuda_ops::rad_cuda_event_record(ev_a_rdy, gs);
                            cuda_ops::rad_cuda_stream_wait_event(cs, ev_a_rdy);
                            comm.rdma_ring_enqueue(0, n_bytes_a, cs);
                            cuda_ops::rad_cuda_event_record(ev_a_dn, cs);
                            a_inflight = true;

                            cuda_ops::rad_cuda_stream_wait_event(gs, ev_b_dn);
                            self.enqueue_ffn_half_off(l, mi_b, rs1 as *const c_void, rr1 as *const c_void, rs1, m_a, gs);
                            cuda_ops::rad_cuda_event_record(ev_b_rdy, gs);
                            cuda_ops::rad_cuda_stream_wait_event(cs, ev_b_rdy);
                            comm.rdma_ring_enqueue(1, n_bytes_b, cs);
                            cuda_ops::rad_cuda_event_record(ev_b_dn, cs);
                            b_inflight = true;
                        }
                        if a_inflight {
                            cuda_ops::rad_cuda_stream_wait_event(gs, ev_a_dn);
                        }
                        if b_inflight {
                            cuda_ops::rad_cuda_stream_wait_event(gs, ev_b_dn);
                        }
                        if is_last {
                            let str_b = (self.d_streams.ptr as *mut u8).add(m_a * 4 * d * 2) as *mut c_void;
                            let hc_b = (self.d_h_coeff.ptr as *const u8).add(m_a * 24 * 4) as *const f32;
                            let pb_b = (self.d_pre_b.ptr as *mut u8).add(m_a * 4 * 4) as *mut c_void;
                            let norm_b = (self.d_normed.ptr as *mut u8).add(m_a * d * 2) as *mut c_void;
                            cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(
                                self.d_streams.ptr,
                                rs0 as *const c_void,
                                rr0 as *const c_void,
                                self.d_h_coeff.ptr as *const f32,
                                self.d_pre_b.ptr,
                                self.final_norm.ptr,
                                self.d_normed.ptr,
                                mi_a,
                                d as i32,
                                tc.hc_sinkhorn_iters as i32,
                                tc.rms_norm_eps,
                                tc.hc_eps,
                                gs,
                            );
                            cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(
                                str_b,
                                rs1 as *const c_void,
                                rr1 as *const c_void,
                                hc_b,
                                pb_b,
                                self.final_norm.ptr,
                                norm_b,
                                mi_b,
                                d as i32,
                                tc.hc_sinkhorn_iters as i32,
                                tc.rms_norm_eps,
                                tc.hc_eps,
                                gs,
                            );
                            self.maybe_tap_final_layer(mi, gs);
                        }
                    } else {
                        if use_hoisted_rope {
                            let has_s0 = (s_beg..s_end).any(|l| tc.compress_ratios.get(l).copied().unwrap_or(0) == 0);
                            let has_s1 = (s_beg..s_end).any(|l| tc.compress_ratios.get(l).copied().unwrap_or(0) > 0);
                            if has_s0 {
                                cuda_ops::rad_cuda_janght_precompute_rope_cs(
                                    mi,
                                    0,
                                    std::ptr::null(),
                                    d_pos_ptr,
                                    tc.qk_rope_head_dim as i32,
                                    tc.rope_theta,
                                    0,
                                    1.0f32,
                                    0,
                                    gs,
                                );
                            }
                            if has_s1 {
                                cuda_ops::rad_cuda_janght_precompute_rope_cs(
                                    mi,
                                    0,
                                    std::ptr::null(),
                                    d_pos_ptr,
                                    tc.qk_rope_head_dim as i32,
                                    tc.compress_rope_theta,
                                    tc.rope_scaling.original_max_position_embeddings as i32,
                                    1.0f32,
                                    1,
                                    gs,
                                );
                            }
                        }
                        for l in s_beg..s_end {
                            let eng_opt = self.engram_layers.iter().position(|e| e.layer_id == l);
                            if let Some(e_idx) = eng_opt {
                                if l > 0 {
                                    cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(
                                        self.d_streams.ptr,
                                        rs1 as *const c_void,
                                        rr1 as *const c_void,
                                        self.d_h_coeff.ptr as *const f32,
                                        mi,
                                        d as i32,
                                        tc.hc_sinkhorn_iters as i32,
                                        tc.hc_eps,
                                        gs,
                                    );
                                }
                                self.enqueue_engram_wkv_gate_from(e_idx, self.h_engram_stage[e_idx].ptr, m, comm, true, gs);
                            }
                            let prev_mix = if l > 0 && eng_opt.is_none() {
                                Some((rs1 as *const c_void, rr1 as *const c_void))
                            } else {
                                None
                            };
                            self.enqueue_attn_half_multi(l, m, slot_ctx, dsa_mode, prev_mix, branch_dst0, comm, use_hoisted_rope, gs);
                            comm.rdma_ring_enqueue(0, n_bytes, gs);
                            self.enqueue_ffn_half(l, mi, rs0 as *const c_void, rr0 as *const c_void, branch_dst1, gs);
                            comm.rdma_ring_enqueue(1, n_bytes, gs);
                        }
                        if is_last {
                            cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(
                                self.d_streams.ptr,
                                rs1 as *const c_void,
                                rr1 as *const c_void,
                                self.d_h_coeff.ptr as *const f32,
                                self.d_pre_b.ptr,
                                self.final_norm.ptr,
                                self.d_normed.ptr,
                                mi,
                                d as i32,
                                tc.hc_sinkhorn_iters as i32,
                                tc.rms_norm_eps,
                                tc.hc_eps,
                                gs,
                            );
                            self.maybe_tap_final_layer(mi, gs);
                        }
                    }
                })
            }
            .map_err(CudaFail)?;
            g_segs.push(g);
        }
        if self.mega_multi_graphs.len() >= 52 {
            self.mega_multi_graphs.retain(|k, _| k.0 == dsa_mode && k.2 == slot_ctx);
            if self.mega_multi_graphs.len() >= 52 {
                self.mega_multi_graphs.clear();
            }
            Self::trim_host_heap();
        }
        self.mega_multi_graphs.insert(mkey, g_segs);
        Ok(())
    }

    pub(crate) fn capture_head_multi_graph(
        &mut self,
        m: usize,
        slot_ctx: usize,
        comm: &Tp2Comm,
    ) -> Result<()> {
        let hkey = (m, slot_ctx, crate::engine::tune_use_cert_head());
        if self.head_multi_graphs.contains_key(&hkey) {
            return Ok(());
        }
        let mi = m as i32;
        let has_mtp = self.mtp.is_some();
        let g = unsafe {
            CudaCapturedGraph::capture(|gs| {
                if has_mtp {
                    self.aux_stream.fork(gs);
                    if let Some(ref mtp) = self.mtp {
                        self.enqueue_update_mtp_multi_aux(mtp, mi, slot_ctx as i32, self.aux_stream.stream);
                    }
                }
                self.head_proj_cert_argmax(self.d_normed.ptr, mi, comm, gs);
                if has_mtp {
                    self.aux_stream.join(gs);
                }
            })
        }
        .map_err(CudaFail)?;
        self.head_multi_graphs.insert(hkey, g);
        Ok(())
    }

    pub fn prewarm_decode_graphs(&mut self, comm: &mut Tp2Comm) -> Result<()> {
        if self.world != 2 || !comm.rdma_ring_active() || self.max_ctx < 4096 || self.layers.is_empty() {
            return Ok(());
        }
        if comm.rdma_ptrs_slot(0).is_none() || comm.rdma_ptrs_slot(1).is_none() {
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        let serve_slot_ctx = if self.max_ctx >= 65536 {
            (self.max_ctx / 8).min(65536)
        } else if self.max_ctx >= 16384 {
            8192usize
        } else if self.max_ctx >= 8192 {
            4096usize
        } else {
            self.max_ctx
        };
        let no_multi = std::env::var("RAD_NO_MULTI_GRAPH").map(|v| v == "1").unwrap_or(false);
        let mut n_multi = 0usize;
        let mut n_head = 0usize;
        let mut n_mtp_multi = 0usize;
        if !no_multi {
            let dsa_modes: &[usize] = if self.cfg.text_config.index_topk > 0 && !self.idx_slots.is_empty() {
                &[0usize, 1, 2]
            } else {
                &[0usize]
            };
            let multi_ms: &[usize] = &[4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 36, 40, 44, 48];
            let multi_dsa1_ms: &[usize] = &[4, 8, 12, 16];
            for &dsa_mode in dsa_modes {
                let ms_for_mode = if dsa_mode == 1 { multi_dsa1_ms } else { multi_ms };
                for &m in ms_for_mode {
                    self.capture_mega_multi_graph(dsa_mode, m, serve_slot_ctx, comm)
                        .map_err(|e| anyhow::anyhow!("prewarm multi dsa={} m={}: {}", dsa_mode, m, e))?;
                    n_multi += 1;
                }
            }
            for &m in multi_ms {
                self.capture_head_multi_graph(m, serve_slot_ctx, comm)
                    .map_err(|e| anyhow::anyhow!("prewarm head m={}: {}", m, e))?;
                n_head += 1;
            }
            if let Some(mtp) = self.mtp.take() {
                let blk_full = self.cfg.text_config.dspark_block_size.max(2).min(8);
                let c8_blk4 = multi_c8_blk4();
                if blk_full * 8 <= 48 {
                    let mut cap_res = Ok(());
                    for nu in 1..=8usize {
                        let nu_blk = if c8_blk4 && nu * blk_full > 32 {
                            (32 / nu).max(2).min(blk_full)
                        } else if nu * blk_full > 48 {
                            (48 / nu).max(1).min(blk_full)
                        } else {
                            blk_full
                        };
                        if let Err(e) = self.capture_mtp_multi_mega_graph(&mtp, nu, nu_blk, nu_blk, serve_slot_ctx, false, comm) {
                            cap_res = Err(anyhow::anyhow!("prewarm mtp_multi u={} sc=false: {}", nu, e));
                            break;
                        }
                        n_mtp_multi += 1;
                    }
                    if cap_res.is_ok() && dspark_pos_shift() == 0 {
                        for nu in 1..=4usize {
                            if let Err(e) = self.capture_mtp_multi_mega_graph(&mtp, nu, blk_full, blk_full, serve_slot_ctx, true, comm) {
                                cap_res = Err(anyhow::anyhow!("prewarm mtp_multi u={} sc=true: {}", nu, e));
                                break;
                            }
                            n_mtp_multi += 1;
                        }
                    }
                    self.mtp = Some(mtp);
                    cap_res?;
                } else {
                    self.mtp = Some(mtp);
                }
            }
        }
        let orig_base = self.kv_slot_base;
        let orig_ctx = self.kv_slot_ctx;
        let orig_raw = self.kv_raw_base;
        let orig_dsa = self.dsa_slot_valid;
        self.kv_slot_base = 0;
        self.kv_slot_ctx = self.max_ctx;
        self.kv_raw_base = 0;
        self.dsa_slot_valid = true;
        let single_ms: &[usize] = &[
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16,
        ];
        let mut n_single = 0usize;
        let mut n_head_s = 0usize;
        let mut n_mtp_s = 0usize;
        let mut n_tree = 0usize;
        for &m in single_ms {
            self.capture_mega_layer_graph(m, 0, comm)
                .map_err(|e| anyhow::anyhow!("prewarm single m={}: {}", m, e))?;
            n_single += 1;
            self.capture_head_mtp_graph(m, comm)
                .map_err(|e| anyhow::anyhow!("prewarm head_mtp m={}: {}", m, e))?;
            n_head_s += 1;
        }
        let has_dsa = self.cfg.text_config.index_topk > 0 && !self.idx_slots.is_empty() && self.max_ctx > 2048;
        if has_dsa {
            let single_dsa1_ms: &[usize] = &[1, 2, 4, 5, 6];
            for &m in single_dsa1_ms {
                self.capture_mega_layer_graph(m, 768, comm)
                    .map_err(|e| anyhow::anyhow!("prewarm single dsa1 m={}: {}", m, e))?;
                n_single += 1;
            }
            let single_dsa2_ms: &[usize] = &[1, 2, 4, 5, 6, 8, 10, 12];
            for &m in single_dsa2_ms {
                self.capture_mega_layer_graph(m, 2048, comm)
                    .map_err(|e| anyhow::anyhow!("prewarm single dsa2 m={}: {}", m, e))?;
                n_single += 1;
            }
        }
        if let Some(mtp) = self.mtp.take() {
            let blk = self.cfg.text_config.dspark_block_size.max(2).min(8);
            let sw = self.cfg.text_config.sliding_window;
            let want_mode1 = sw == 0 || sw >= 1024;
            let mut cap_res = Ok(());
            for mtp_mode in [0u8, 1u8] {
                if let Err(e) = self.capture_mtp_mega_graph(&mtp, mtp_mode, comm) {
                    cap_res = Err(anyhow::anyhow!("prewarm mtp_mega mode={}: {}", mtp_mode, e));
                    break;
                }
                n_mtp_s += 1;
            }
            if cap_res.is_ok() {
                let pre_offs: &[usize] = &[1, 2, 3, 4, 5, 6, 8, 10, 12];
                for &head_off in pre_offs {
                    let cur_blk = head_off + blk;
                    if cur_blk > 28 {
                        continue;
                    }
                    if let Err(e) = self.capture_mtp_prefix_mega_graph(&mtp, cur_blk, head_off, 0, comm) {
                        cap_res = Err(anyhow::anyhow!("prewarm mtp_prefix cb={} ho={} m0: {}", cur_blk, head_off, e));
                        break;
                    }
                    n_mtp_s += 1;
                    if want_mode1 && cur_blk <= 16 {
                        if let Err(e) = self.capture_mtp_prefix_mega_graph(&mtp, cur_blk, head_off, 1, comm) {
                            cap_res = Err(anyhow::anyhow!("prewarm mtp_prefix cb={} ho={} m1: {}", cur_blk, head_off, e));
                            break;
                        }
                        n_mtp_s += 1;
                    }
                }
            }
            self.mtp = Some(mtp);
            cap_res?;
        }
        for tm in 4..=12usize {
            self.capture_mega_tree_graph(tm, 0, comm)
                .map_err(|e| anyhow::anyhow!("prewarm tree dsa0 tm={}: {}", tm, e))?;
            n_tree += 1;
            self.capture_tree_head_graph(tm, comm)
                .map_err(|e| anyhow::anyhow!("prewarm tree_head tm={}: {}", tm, e))?;
            n_tree += 1;
        }
        self.kv_slot_base = orig_base;
        self.kv_slot_ctx = orig_ctx;
        self.kv_raw_base = orig_raw;
        self.dsa_slot_valid = orig_dsa;
        let mut done = [1u8; 4];
        comm.bcast_small_rdma(0, &mut done)?;
        if self.rank == 0 {
            println!(
                "[load] pre-captured {} multi-user graphs in {:.2}s (single={}, head_s={}, mtp_s={}, tree={}, head={}, mtp_multi={}, slot_ctx={})",
                n_multi,
                t0.elapsed().as_secs_f64(),
                n_single,
                n_head_s,
                n_mtp_s,
                n_tree,
                n_head,
                n_mtp_multi,
                serve_slot_ctx
            );
            let _ = std::io::Write::flush(&mut std::io::stdout());
        }
        Ok(())
    }

    fn forward_multi_layers(
        &mut self,
        tokens: &[i32],
        slot_bases: &[i32],
        slot_pos: &[i32],
        slot_ctx: usize,
        use_graph: bool,
        comm: &mut Tp2Comm,
    ) -> Result<()> {
        let m = tokens.len();
        let mi = m as i32;
        let tc = self.cfg.text_config.clone();
        let d = tc.hidden_size;
        let stream: CudaStream = std::ptr::null_mut();

        let tok_bytes = unsafe { std::slice::from_raw_parts(tokens.as_ptr() as *const u8, m * 4) };
        let base_bytes = unsafe { std::slice::from_raw_parts(slot_bases.as_ptr() as *const u8, m * 4) };
        let pos_bytes = unsafe { std::slice::from_raw_parts(slot_pos.as_ptr() as *const u8, m * 4) };
        self.d_tok_ids.copy_from(tok_bytes, Some(stream)).map_err(CudaFail)?;
        self.d_multi_bases.copy_from(base_bytes, Some(stream)).map_err(CudaFail)?;
        self.d_multi_pos.copy_from(pos_bytes, Some(stream)).map_err(CudaFail)?;

        unsafe {
            self.embed_to_mhc(self.d_tok_ids.ptr as *const i32, self.d_streams.ptr, mi, stream);
        }

        let rdma_ptrs = comm.rdma_ptrs();
        static MULTI_NO_I8_COMM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let no_i8_comm = *MULTI_NO_I8_COMM.get_or_init(|| {
            std::env::var("RAD_NO_PREFILL_I8_COMM").map(|v| v == "1").unwrap_or(false)
        });
        let elems = m * d;
        let i8_bytes = (elems / 32) * 36;
        let use_i8_rdma = !use_graph
            && !no_i8_comm
            && self.world > 1
            && m >= 256
            && (elems & 31) == 0
            && i8_bytes <= 40 * 1024 * 1024
            && comm.rdma_ptrs_slot(0).is_some()
            && comm.rdma_ptrs_slot(1).is_some();
        let (branch_dst0, branch_dst1) = if use_i8_rdma {
            (self.d_branch_out.ptr, self.d_branch_out.ptr)
        } else {
            (
                rdma_ptrs.map(|(s, _)| s).unwrap_or(self.d_branch_out.ptr),
                comm.rdma_ptrs_slot(1).map(|(s, _)| s).unwrap_or(self.d_branch_out.ptr),
            )
        };
        let graph_ok = use_graph && rdma_ptrs.is_some();

        let mut cur_engram_pf = if !self.engram_layers.is_empty() {
            if self.engram_host_rank == 0 {
                if self.rank == 0 {
                    let fallback;
                    let ctx_slice: &[[i32; 4]] = if self.multi_engram_ctx.len() == m {
                        &self.multi_engram_ctx
                    } else {
                        fallback = tokens.iter().map(|&t| [t, -1, -1, -1]).collect::<Vec<_>>();
                        &fallback
                    };
                    self.engram_host.as_ref().map(|eh| {
                        if m <= 64 {
                            eh.start_prefetch_ctx_staged(ctx_slice)
                        } else {
                            eh.start_prefetch_ctx(ctx_slice)
                        }
                    })
                } else {
                    None
                }
            } else {
                let c_len = m * 16;
                let mut cbuf = vec![0u8; c_len];
                if self.rank == 0 {
                    let fallback;
                    let ctx_slice: &[[i32; 4]] = if self.multi_engram_ctx.len() == m {
                        &self.multi_engram_ctx
                    } else {
                        fallback = tokens.iter().map(|&t| [t, -1, -1, -1]).collect::<Vec<_>>();
                        &fallback
                    };
                    let cbytes = unsafe { std::slice::from_raw_parts(ctx_slice.as_ptr() as *const u8, c_len) };
                    cbuf.copy_from_slice(cbytes);
                }
                comm.bcast_small_rdma(0, &mut cbuf)?;
                if self.rank == 0 {
                    None
                } else {
                    let mut ctx_vec = Vec::with_capacity(m);
                    for mr in 0..m {
                        let off = mr * 16;
                        ctx_vec.push([
                            i32::from_le_bytes([cbuf[off], cbuf[off + 1], cbuf[off + 2], cbuf[off + 3]]),
                            i32::from_le_bytes([cbuf[off + 4], cbuf[off + 5], cbuf[off + 6], cbuf[off + 7]]),
                            i32::from_le_bytes([cbuf[off + 8], cbuf[off + 9], cbuf[off + 10], cbuf[off + 11]]),
                            i32::from_le_bytes([cbuf[off + 12], cbuf[off + 13], cbuf[off + 14], cbuf[off + 15]]),
                        ]);
                    }
                    self.engram_host.as_ref().map(|eh| {
                        if m <= 64 {
                            eh.start_prefetch_ctx_staged(&ctx_vec)
                        } else {
                            eh.start_prefetch_ctx(&ctx_vec)
                        }
                    })
                }
            }
        } else {
            None
        };

        let max_pos = slot_pos.iter().copied().max().unwrap_or(0).max(0) as usize;
        let topk_n = tc.index_topk;
        let dsa_mode: usize = if topk_n == 0 || max_pos + 1 <= topk_n {
            0
        } else if max_pos + 1 <= topk_n * 2 {
            1
        } else {
            2
        };
        self.last_multi_dsa_mode = dsa_mode;

        let use_ring = graph_ok && comm.rdma_ring_active();
        if use_ring {
            let segs = self.ring_engram_segments(self.layers.len());
            let mkey = (dsa_mode, m, slot_ctx);
            self.capture_mega_multi_graph(dsa_mode, m, slot_ctx, comm)?;
            for (si, &(_, _, eng_opt)) in segs.iter().enumerate() {
                if let Some(e_idx) = eng_opt {
                    self.fetch_one_engram_table_ring(e_idx, m, &mut cur_engram_pf, comm, stream)?;
                }
                self.mega_multi_graphs.get(&mkey).unwrap()[si].launch_on(stream).map_err(CudaFail)?;
            }
        } else {
        for l in 0..self.layers.len() {
            if let Some(e_idx) = self.engram_layers.iter().position(|e| e.layer_id == l) {
                let table_idx = self.engram_layers[e_idx].table_idx;
                let eng_bytes = m * 24 * 264;
                let eng_dptr: *const c_void = if self.rank == self.engram_host_rank {
                    let row_buf = cur_engram_pf
                        .as_mut()
                        .unwrap()
                        .take_table(table_idx)?;
                    let bytes = row_buf.as_bytes();
                    if self.world > 1 {
                        if let Some(dp) = comm.bcast_bytes_rdma_to_dptr(self.engram_host_rank, Some(bytes), bytes.len(), stream)? {
                            dp
                        } else {
                            let _ = comm.bcast_bytes_rdma(self.engram_host_rank, Some(bytes), bytes.len())?;
                            self.copy_to_attn_out(bytes, Some(stream))?;
                            self.ptr_attn_out() as *const c_void
                        }
                    } else {
                        self.copy_to_attn_out(bytes, Some(stream))?;
                        self.ptr_attn_out() as *const c_void
                    }
                } else if let Some(dp) = comm.bcast_bytes_rdma_to_dptr(self.engram_host_rank, None, eng_bytes, stream)? {
                    dp
                } else {
                    let row_bytes = comm.bcast_bytes_rdma(self.engram_host_rank, None, eng_bytes)?;
                    self.copy_to_attn_out(&row_bytes, Some(stream))?;
                    self.ptr_attn_out() as *const c_void
                };
                unsafe {
                    cuda_ops::rad_cuda_engram_decode_fp8_to_f16(
                        eng_dptr,
                        self.ptr_engram_in(),
                        (m * 24) as i32,
                        stream,
                    );
                    let ew = &self.engram_layers[e_idx];
                    self.exl3_proj(self.ptr_engram_in(), &ew.wkv, self.ptr_engram_kv(), mi, 0, stream);
                    cuda_ops::rad_cuda_engram_gate_f32(
                        self.d_streams.ptr,
                        self.ptr_engram_kv(),
                        ew.q_weight.ptr,
                        ew.k_weight.ptr,
                        mi,
                        d as i32,
                        tc.rms_norm_eps,
                        stream,
                    );
                }
            }
            if graph_ok {
                let gkey = (l * 4 + dsa_mode, m, slot_ctx);
                if !self.attn_multi_graphs.contains_key(&gkey) {
                    let has_engram = self.engram_layers.iter().any(|e| e.layer_id == l);
                    let prev_mix = if l > 0 && !has_engram {
                        comm.rdma_ptrs_slot(1).map(|(s, r)| (s as *const c_void, r as *const c_void))
                    } else {
                        None
                    };
                    let g = unsafe {
                        CudaCapturedGraph::capture(|gs| {
                            self.enqueue_attn_half_multi(l, m, slot_ctx, dsa_mode, prev_mix, branch_dst0, comm, false, gs);
                        })
                    }
                    .map_err(CudaFail)?;
                    self.attn_multi_graphs.insert(gkey, g);
                }
                self.attn_multi_graphs.get(&gkey).unwrap().launch_on(stream).map_err(CudaFail)?;
            } else {
                unsafe {
                    self.enqueue_attn_half_multi(l, m, slot_ctx, dsa_mode, None, branch_dst0, comm, false, stream);
                }
            }
            let pf0 = Some((self.layers[l].shared_w1.trellis.ptr as *const c_void, self.layers[l].shared_w1.trellis.len));
            let (b_self, b_peer) = if use_i8_rdma {
                let (s_ptr, r_ptr) = comm.rdma_ptrs_slot(0).unwrap();
                comm.rdma_drain_slot(0);
                unsafe {
                    cuda_ops::rad_cuda_quant_f16_to_i8_blk32(self.d_branch_out.ptr, s_ptr, elems as i32, stream);
                }
                rad_cuda::sync_stream(stream).map_err(CudaFail)?;
                comm.rdma_exchange_mapped_slot(i8_bytes, 0)?;
                unsafe {
                    cuda_ops::rad_cuda_dequant_i8_blk32_to_f16(r_ptr, self.d_shared_out.ptr, elems as i32, stream);
                }
                (self.d_branch_out.ptr as *const c_void, self.d_shared_out.ptr as *const c_void)
            } else {
                self.exchange_branch_slot_pf(m, 0, pf0, comm)?
            };
            if graph_ok {
                let gkey = (l, m);
                if !self.ffn_graphs.contains_key(&gkey) {
                    let g = unsafe {
                        CudaCapturedGraph::capture(|gs| {
                            self.enqueue_ffn_half(l, mi, b_self, b_peer, branch_dst1, gs);
                        })
                    }
                    .map_err(CudaFail)?;
                    self.ffn_graphs.insert(gkey, g);
                }
                self.ffn_graphs.get(&gkey).unwrap().launch_on(stream).map_err(CudaFail)?;
            } else {
                unsafe {
                    self.enqueue_ffn_half(l, mi, b_self, b_peer, branch_dst1, stream);
                }
            }
            let pf1 = if l + 1 < self.layers.len() {
                Some((self.layers[l + 1].wq_a.trellis.ptr as *const c_void, self.layers[l + 1].wq_a.trellis.len))
            } else {
                None
            };
            let (b_self2, b_peer2) = if use_i8_rdma {
                let (s_ptr, r_ptr) = comm.rdma_ptrs_slot(1).unwrap();
                comm.rdma_drain_slot(1);
                unsafe {
                    cuda_ops::rad_cuda_quant_f16_to_i8_blk32(self.d_branch_out.ptr, s_ptr, elems as i32, stream);
                }
                rad_cuda::sync_stream(stream).map_err(CudaFail)?;
                comm.rdma_exchange_mapped_slot(i8_bytes, 1)?;
                unsafe {
                    cuda_ops::rad_cuda_dequant_i8_blk32_to_f16(r_ptr, self.d_shared_out.ptr, elems as i32, stream);
                }
                (self.d_branch_out.ptr as *const c_void, self.d_shared_out.ptr as *const c_void)
            } else {
                self.exchange_branch_slot_pf(m, 1, pf1, comm)?
            };
            let next_is_engram = l + 1 < self.layers.len() && self.engram_layers.iter().any(|e| e.layer_id == l + 1);
            if !(graph_ok && l + 1 < self.layers.len() && !next_is_engram) {
                unsafe {
                    if next_is_engram {
                        cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(
                            self.d_streams.ptr,
                            b_self2,
                            b_peer2,
                            self.d_h_coeff.ptr as *const f32,
                            mi,
                            d as i32,
                            tc.hc_sinkhorn_iters as i32,
                            tc.hc_eps,
                            stream,
                        );
                    } else {
                        let next_norm = if l + 1 < self.layers.len() {
                            self.layers[l + 1].attn_norm.ptr
                        } else {
                            self.final_norm.ptr
                        };
                        cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(
                            self.d_streams.ptr,
                            b_self2,
                            b_peer2,
                            self.d_h_coeff.ptr as *const f32,
                            self.d_pre_b.ptr,
                            next_norm,
                            self.d_normed.ptr,
                            mi,
                            d as i32,
                            tc.hc_sinkhorn_iters as i32,
                            tc.rms_norm_eps,
                            tc.hc_eps,
                            stream,
                        );
                        if l + 1 == self.layers.len() {
                            self.maybe_tap_final_layer(mi, stream);
                        }
                    }
                }
            }
        }
        }
        Ok(())
    }

    pub fn step_multi(
        &mut self,
        tokens: &[i32],
        slot_bases: &[i32],
        slot_pos: &[i32],
        slot_ctx: usize,
        comm: &mut Tp2Comm,
    ) -> Result<Vec<i32>> {
        let m = tokens.len();
        anyhow::ensure!(m > 0 && m <= MAX_DECODE_BATCH && slot_bases.len() == m && slot_pos.len() == m);
        let mi = m as i32;
        let stream: CudaStream = std::ptr::null_mut();
        let rdma_ptrs = comm.rdma_ptrs();
        static NO_MULTI_GRAPH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let no_graph = *NO_MULTI_GRAPH.get_or_init(|| std::env::var("RAD_NO_MULTI_GRAPH").map(|v| v == "1").unwrap_or(false));
        let use_graph = !no_graph && rdma_ptrs.is_some();
        self.forward_multi_layers(tokens, slot_bases, slot_pos, slot_ctx, use_graph, comm)?;

        let has_mtp = self.mtp.is_some();
        if use_graph {
            let hkey = (m, slot_ctx, crate::engine::tune_use_cert_head());
            self.capture_head_multi_graph(m, slot_ctx, comm)?;
            self.head_multi_graphs.get(&hkey).unwrap().launch_on(stream).map_err(CudaFail)?;
        } else {
            unsafe {
                if has_mtp {
                    self.aux_stream.fork(stream);
                    if let Some(ref mtp) = self.mtp {
                        self.enqueue_update_mtp_multi_aux(mtp, mi, slot_ctx as i32, self.aux_stream.stream);
                    }
                }
                self.head_proj_cert_argmax(self.d_normed.ptr, mi, comm, stream);
                if has_mtp {
                    self.aux_stream.join(stream);
                }
            }
        }
        rad_cuda::sync_stream(stream).map_err(CudaFail)?;
        let mut best_vals = self.d_best_val.as_f32_slice()[..m].to_vec();
        let mut best_ids: Vec<i32> = unsafe { std::slice::from_raw_parts(self.d_best_id.ptr as *const i32, m) }.to_vec();
        let offset = (self.rank * self.head.n) as i32;
        for id in &mut best_ids {
            *id += offset;
        }
        comm.all_reduce_argmax(&mut best_vals, &mut best_ids)?;
        Ok(best_ids)
    }

    pub fn prefill_multi(
        &mut self,
        tokens: &[i32],
        slot_bases: &[i32],
        slot_pos: &[i32],
        last_indices: &[i32],
        slot_ctx: usize,
        comm: &mut Tp2Comm,
    ) -> Result<Vec<i32>> {
        let m = tokens.len();
        let n_out = last_indices.len();
        anyhow::ensure!(m > 0 && m <= MAX_DEC_PREFILL && slot_bases.len() == m && slot_pos.len() == m && n_out > 0 && n_out <= MAX_DECODE_BATCH);
        let d = self.cfg.text_config.hidden_size;
        let stream: CudaStream = std::ptr::null_mut();
        self.forward_multi_layers(tokens, slot_bases, slot_pos, slot_ctx, false, comm)?;

        let idx_bytes = unsafe { std::slice::from_raw_parts(last_indices.as_ptr() as *const u8, n_out * 4) };
        self.d_gather_idx.copy_from(idx_bytes, Some(stream)).map_err(CudaFail)?;
        let has_mtp = self.mtp.is_some();
        unsafe {
            if has_mtp {
                self.aux_stream.fork(stream);
                if let Some(ref mtp) = self.mtp {
                    self.enqueue_update_mtp_multi_aux(mtp, m as i32, slot_ctx as i32, self.aux_stream.stream);
                }
            }
            cuda_ops::rad_cuda_gather_rows_f16(
                self.d_normed.ptr,
                self.d_branch_out.ptr,
                self.d_gather_idx.ptr as *const i32,
                n_out as i32,
                d as i32,
                stream,
            );
            self.head_proj_cert_argmax(self.d_branch_out.ptr, n_out as i32, comm, stream);
            if has_mtp {
                self.aux_stream.join(stream);
            }
        }
        rad_cuda::sync_device().map_err(CudaFail)?;
        let mut best_vals = self.d_best_val.as_f32_slice()[..n_out].to_vec();
        let mut best_ids: Vec<i32> = unsafe { std::slice::from_raw_parts(self.d_best_id.ptr as *const i32, n_out) }.to_vec();
        let offset = (self.rank * self.head.n) as i32;
        for id in &mut best_ids {
            *id += offset;
        }
        comm.all_reduce_argmax(&mut best_vals, &mut best_ids)?;
        Ok(best_ids)
    }

    pub(crate) fn capture_mtp_multi_mega_graph(
        &mut self,
        mtp: &DsparkMtp,
        n_users: usize,
        n_steps: usize,
        blk: usize,
        slot_ctx: usize,
        b2_clean_prefix: bool,
        comm: &Tp2Comm,
    ) -> Result<()> {
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size;
        let m_tot = n_users * blk;
        let mi = m_tot as i32;
        let n_head = n_users * n_steps;
        let allow_multi_sl = std::env::var("RAD_MULTI_SHORTLIST").map(|v| v == "1").unwrap_or(false);
        let use_shortlist = allow_multi_sl && self.use_draft_shortlist() && n_head <= 64;
        let mkey = (n_users, n_steps, slot_ctx, use_shortlist, b2_clean_prefix);
        if self.mtp_multi_mega_graphs.contains_key(&mkey) {
            return Ok(());
        }
        let Some((rs0, rr0)) = comm.rdma_ptrs_slot(0) else {
            return Ok(());
        };
        let Some((rs1, rr1)) = comm.rdma_ptrs_slot(1) else {
            return Ok(());
        };
        let branch_dst0 = rs0;
        let branch_dst1 = rs1;
        let n_heads_local = tc.num_attention_heads / self.world;
        let attn_scale = 1.0f32 / (tc.head_dim as f32).sqrt();
        let v_local = self.head.n;
        let m_rank = tc.dspark_markov_rank.max(1) as i32;
        let offset = (self.rank * v_local) as i32;
        let qnorm_on = dspark_qnorm_enabled();
        let pos_shift = dspark_pos_shift();
        let do_l0_dedup_multi = n_users >= 1 && n_users <= 8 && blk >= 3 && (n_users + 1) < m_tot;
        let has_conf = mtp.conf_head.is_some() && m_tot <= 64;
        let in_graph_mk_multi = m_rank == 256 && n_users <= 8 && n_steps <= 8;
        let hslot_off = (MAX_BATCH + 32) * 4;
        let b1_tok_off = (MAX_BATCH + 128) * 4;
        let d_bases = self.d_multi_bases.ptr as *const i32;
        let d_bases_exp = unsafe { (self.d_multi_bases.ptr as *const u8).add(64 * 4) as *const i32 };
        let d_pos = self.d_multi_pos.ptr as *const i32;
        let d_pos_b1 = unsafe { (self.d_multi_pos.ptr as *const u8).add(64 * 4) as *const i32 };
        let d_pos0 = self.d_gather_idx.ptr as *const i32;
        let d_hslot_ptr = unsafe { (self.d_tok_ids.ptr as *const u8).add(hslot_off) as *const i32 };
        let d_b1_tok_ptr = unsafe { (self.d_tok_ids.ptr as *const u8).add(b1_tok_off) as *const i32 };
        let n_bytes = m_tot * d * 2;
        let g = unsafe {
            CudaCapturedGraph::capture(|gs| {
                if b2_clean_prefix {
                    self.embed_to_mhc(d_b1_tok_ptr, self.d_streams.ptr, mi, gs);
                    for l in 0..mtp.layers.len() {
                        let lw = &mtp.layers[l];
                        let aux = self.aux_stream.stream;
                        let is_last_p1 = l + 1 == mtp.layers.len();
                        if is_last_p1 {
                            if l > 0 {
                                cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(
                                    self.d_streams.ptr,
                                    rs1 as *const c_void,
                                    rr1 as *const c_void,
                                    self.d_h_coeff.ptr as *const f32,
                                    self.d_pre_b.ptr,
                                    lw.attn_norm.ptr,
                                    self.d_normed.ptr,
                                    mi,
                                    d as i32,
                                    tc.hc_sinkhorn_iters as i32,
                                    tc.rms_norm_eps,
                                    tc.hc_eps,
                                    gs,
                                );
                            } else {
                                cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(
                                    self.d_streams.ptr,
                                    lw.hc_attn_fn.ptr,
                                    self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8),
                                    lw.hc_attn_fn_sc.ptr,
                                    lw.hc_attn_base.ptr,
                                    lw.hc_attn_scale.ptr,
                                    std::ptr::null(),
                                    lw.attn_norm.ptr,
                                    self.d_h_coeff.ptr,
                                    self.d_pre_a.ptr,
                                    self.d_normed.ptr,
                                    mi,
                                    d as i32,
                                    tc.rms_norm_eps,
                                    tc.hc_eps,
                                    gs,
                                );
                            }
                            self.exl3_proj(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, mi, 0, gs);
                            cuda_ops::rad_cuda_kv_norm_rope_scatter_multi_f16(
                                self.d_kv.ptr,
                                lw.kv_norm.ptr,
                                mtp.kv_caches[l].k_cache.ptr,
                                mi,
                                d_bases_exp,
                                d_pos_b1,
                                slot_ctx as i32,
                                SW_DEC_SLOT_RING as i32,
                                tc.head_dim as i32,
                                tc.qk_rope_head_dim as i32,
                                tc.rope_theta,
                                0,
                                tc.rms_norm_eps,
                                gs,
                            );
                        } else {
                            let fuse_i8 = l > 0
                                && mi <= 48
                                && (d & 31) == 0
                                && lw.wq_a.is_mxfp8()
                                && use_i4_for(&lw.wq_a)
                                && lw.wkv.is_mxfp8()
                                && use_i4_for(&lw.wkv);
                            if fuse_i8 {
                                cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_i8(
                                    self.d_streams.ptr,
                                    rs1 as *const c_void,
                                    rr1 as *const c_void,
                                    self.d_h_coeff.ptr as *const f32,
                                    self.d_pre_b.ptr,
                                    lw.attn_norm.ptr,
                                    self.d_normed.ptr,
                                    self.d_pre_a.ptr,
                                    mi,
                                    d as i32,
                                    tc.hc_sinkhorn_iters as i32,
                                    tc.rms_norm_eps,
                                    tc.hc_eps,
                                    gs,
                                    gs,
                                );
                                let dual_ok = self.qkv_a_dual_proj_prequant(self.d_normed.ptr, lw, self.d_q_lora.ptr, self.d_kv.ptr, mi, true, gs);
                                self.aux_stream.fork(gs);
                                cuda_ops::rad_cuda_mhc_coeff_proj_rsqrt_ready(
                                    self.d_streams.ptr,
                                    lw.hc_attn_fn.ptr,
                                    self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8),
                                    lw.hc_attn_fn_sc.ptr,
                                    lw.hc_attn_base.ptr,
                                    lw.hc_attn_scale.ptr,
                                    self.d_h_coeff.ptr,
                                    self.d_pre_a.ptr,
                                    mi,
                                    d as i32,
                                    tc.rms_norm_eps,
                                    tc.hc_eps,
                                    aux,
                                );
                                if !dual_ok {
                                    self.exl3_proj_aux(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, mi, 0, aux);
                                }
                                cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, mi, tc.head_dim as i32, tc.rms_norm_eps, aux);
                                if !dual_ok {
                                    self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, mi, 0, gs);
                                }
                                self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.ptr_q(), mi, gs);
                                if qnorm_on {
                                    cuda_ops::rad_cuda_rms_norm_unit_f16(self.ptr_q(), mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, gs);
                                }
                                self.aux_stream.join(gs);
                            } else {
                                if l > 0 {
                                    cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(self.d_streams.ptr, rs1 as *const c_void, rr1 as *const c_void, self.d_h_coeff.ptr as *const f32, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.hc_eps, gs);
                                }
                                let prev_pre = if l == 0 { std::ptr::null() } else { self.d_pre_b.ptr as *const c_void };
                                cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_attn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8), lw.hc_attn_fn_sc.ptr, lw.hc_attn_base.ptr, lw.hc_attn_scale.ptr, prev_pre, lw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, self.d_normed.ptr, mi, d as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                                let dual_ok = self.qkv_a_dual_proj(self.d_normed.ptr, lw, self.d_q_lora.ptr, self.d_kv.ptr, mi, gs);
                                self.aux_stream.fork(gs);
                                if !dual_ok {
                                    self.exl3_proj_aux(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, mi, 0, aux);
                                }
                                cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, mi, tc.head_dim as i32, tc.rms_norm_eps, aux);
                                if !dual_ok {
                                    self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, mi, 0, gs);
                                }
                                self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.ptr_q(), mi, gs);
                                if qnorm_on {
                                    cuda_ops::rad_cuda_rms_norm_unit_f16(self.ptr_q(), mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, gs);
                                }
                                self.aux_stream.join(gs);
                            }
                            cuda_ops::rad_cuda_rope_yarn_multi_f16(self.ptr_q(), self.d_kv_normed.ptr, mi, n_heads_local as i32, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, d_pos_b1, tc.rope_theta, 0, 1.0f32, gs);
                            cuda_ops::rad_cuda_kv_scatter_multi_f16(
                                self.d_kv_normed.ptr,
                                mtp.kv_caches[l].k_cache.ptr,
                                mi,
                                d_bases_exp,
                                d_pos_b1,
                                slot_ctx as i32,
                                SW_DEC_SLOT_RING as i32,
                                tc.head_dim as i32,
                                gs,
                            );
                            let sink_ptr = (lw.attn_sink.ptr as *const f32).add(self.rank * n_heads_local);
                            cuda_ops::rad_cuda_mqa_attn_sink_causal_multi_f16(
                                self.ptr_q(),
                                mtp.kv_caches[l].k_cache.ptr,
                                std::ptr::null(),
                                sink_ptr,
                                self.ptr_attn_out(),
                                mi,
                                n_heads_local as i32,
                                d_bases_exp,
                                d_pos_b1,
                                slot_ctx as i32,
                                SW_DEC_SLOT_RING as i32,
                                tc.sliding_window as i32,
                                0,
                                attn_scale,
                                tc.qk_rope_head_dim as i32,
                                tc.rope_theta,
                                0,
                                gs,
                            );
                            self.wo_ab_proj(lw, branch_dst0, mi, gs);
                            comm.rdma_ring_enqueue(0, n_bytes, gs);
                            let fuse_ffn_i8 = mi <= 48
                                && (d & 31) == 0
                                && lw.janght_moe.is_some()
                                && lw.shared_w1.is_mxfp8()
                                && use_i4_for(&lw.shared_w1)
                                && lw.shared_w3.is_mxfp8()
                                && use_i4_for(&lw.shared_w3);
                            if fuse_ffn_i8 {
                                cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_i8(self.d_streams.ptr, rs0 as *const c_void, rr0 as *const c_void, self.d_h_coeff.ptr as *const f32, self.d_pre_a.ptr, lw.ffn_norm.ptr, self.d_normed.ptr, self.d_pre_b.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, aux, gs);
                            } else {
                                cuda_ops::rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(self.d_streams.ptr, rs0 as *const c_void, rr0 as *const c_void, lw.hc_ffn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_ffn_fn_i8), lw.hc_ffn_fn_sc.ptr, lw.hc_ffn_base.ptr, lw.hc_ffn_scale.ptr, self.d_pre_a.ptr, lw.ffn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_b.ptr, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                            }
                            let tk = tc.dspark_num_experts_per_tok as i32;
                            self.aux_stream.fork(gs);
                            if fuse_ffn_i8 {
                                cuda_ops::rad_cuda_mhc_coeff_proj_rsqrt_ready(self.d_streams.ptr, lw.hc_ffn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_ffn_fn_i8), lw.hc_ffn_fn_sc.ptr, lw.hc_ffn_base.ptr, lw.hc_ffn_scale.ptr, self.d_h_coeff.ptr, self.d_pre_b.ptr, mi, d as i32, tc.rms_norm_eps, tc.hc_eps, aux);
                            }
                            self.shared_gu_swiglu_proj_prequant(self.d_normed.ptr, lw, self.d_shared_g.ptr, mi, tc.swiglu_limit, true, fuse_ffn_i8, aux);
                            self.exl3_proj_prerot_aux(self.d_shared_g.ptr, &lw.shared_w2, self.d_shared_out.ptr, mi, 0, aux);
                            self.moe_route_layer_prequant(lw, mi, tc.dspark_n_routed_experts as i32, tk, tc.routed_scaling_factor, self.mtp_expert_top_p(), 0, fuse_ffn_i8, gs);
                            self.moe_experts_and_combine(lw, tk, mi, true, branch_dst1, gs);
                            comm.rdma_ring_enqueue(1, n_bytes, gs);
                        }
                    }
                }
                if do_l0_dedup_multi {
                    self.embed_to_mhc(self.d_tok_ids.ptr as *const i32, self.d_streams.ptr, (n_users + 1) as i32, gs);
                } else if b2_clean_prefix {
                    self.embed_to_mhc(self.d_tok_ids.ptr as *const i32, self.d_streams.ptr, mi, gs);
                }
                for l in 0..mtp.layers.len() {
                    let lw = &mtp.layers[l];
                    let aux = self.aux_stream.stream;
                    let l0_d = l == 0 && do_l0_dedup_multi;
                    let qkv_mi = if l0_d { (n_users + 1) as i32 } else { mi };
                    let fuse_i8 = l > 0
                        && qkv_mi <= 48
                        && (d & 31) == 0
                        && lw.wq_a.is_mxfp8()
                        && use_i4_for(&lw.wq_a)
                        && lw.wkv.is_mxfp8()
                        && use_i4_for(&lw.wkv);
                    if fuse_i8 {
                        cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_i8(
                            self.d_streams.ptr,
                            rs1 as *const c_void,
                            rr1 as *const c_void,
                            self.d_h_coeff.ptr as *const f32,
                            self.d_pre_b.ptr,
                            lw.attn_norm.ptr,
                            self.d_normed.ptr,
                            self.d_pre_a.ptr,
                            qkv_mi,
                            d as i32,
                            tc.hc_sinkhorn_iters as i32,
                            tc.rms_norm_eps,
                            tc.hc_eps,
                            gs,
                            gs,
                        );
                        let dual_ok = self.qkv_a_dual_proj_prequant(self.d_normed.ptr, lw, self.d_q_lora.ptr, self.d_kv.ptr, qkv_mi, true, gs);
                        self.aux_stream.fork(gs);
                        cuda_ops::rad_cuda_mhc_coeff_proj_rsqrt_ready(
                            self.d_streams.ptr,
                            lw.hc_attn_fn.ptr,
                            self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8),
                            lw.hc_attn_fn_sc.ptr,
                            lw.hc_attn_base.ptr,
                            lw.hc_attn_scale.ptr,
                            self.d_h_coeff.ptr,
                            self.d_pre_a.ptr,
                            qkv_mi,
                            d as i32,
                            tc.rms_norm_eps,
                            tc.hc_eps,
                            aux,
                        );
                        if !dual_ok {
                            self.exl3_proj_aux(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, qkv_mi, 0, aux);
                        }
                        cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, qkv_mi, tc.head_dim as i32, tc.rms_norm_eps, aux);
                        if !dual_ok {
                            self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, qkv_mi, 0, gs);
                        }
                        self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.ptr_q(), qkv_mi, gs);
                        if qnorm_on {
                            cuda_ops::rad_cuda_rms_norm_unit_f16(self.ptr_q(), qkv_mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, gs);
                        }
                        self.aux_stream.join(gs);
                    } else {
                        if l > 0 {
                            cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(self.d_streams.ptr, rs1 as *const c_void, rr1 as *const c_void, self.d_h_coeff.ptr as *const f32, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.hc_eps, gs);
                        }
                        let prev_pre = if l == 0 { std::ptr::null() } else { self.d_pre_b.ptr as *const c_void };
                        cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_attn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8), lw.hc_attn_fn_sc.ptr, lw.hc_attn_base.ptr, lw.hc_attn_scale.ptr, prev_pre, lw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, self.d_normed.ptr, qkv_mi, d as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                        let dual_ok = self.qkv_a_dual_proj(self.d_normed.ptr, lw, self.d_q_lora.ptr, self.d_kv.ptr, qkv_mi, gs);
                        self.aux_stream.fork(gs);
                        if !dual_ok {
                            self.exl3_proj_aux(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, qkv_mi, 0, aux);
                        }
                        cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, qkv_mi, tc.head_dim as i32, tc.rms_norm_eps, aux);
                        if !dual_ok {
                            self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, qkv_mi, 0, gs);
                        }
                        self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.ptr_q(), qkv_mi, gs);
                        if qnorm_on {
                            cuda_ops::rad_cuda_rms_norm_unit_f16(self.ptr_q(), qkv_mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, gs);
                        }
                        self.aux_stream.join(gs);
                    }
                    if l0_d {
                        if n_users == 1 {
                            cuda_ops::rad_cuda_dspark_l0_dedup_scatter_f16(
                                self.d_streams.ptr,
                                self.ptr_q(),
                                self.d_kv_normed.ptr,
                                self.d_h_coeff.ptr,
                                self.d_pre_a.ptr,
                                blk as i32,
                                d as i32,
                                (n_heads_local * tc.head_dim) as i32,
                                tc.head_dim as i32,
                                gs,
                            );
                        } else {
                            cuda_ops::rad_cuda_dspark_l0_dedup_multi_scatter_f16(
                                self.d_streams.ptr,
                                self.ptr_q(),
                                self.d_kv_normed.ptr,
                                self.d_h_coeff.ptr,
                                self.d_pre_a.ptr,
                                n_users as i32,
                                blk as i32,
                                d as i32,
                                (n_heads_local * tc.head_dim) as i32,
                                tc.head_dim as i32,
                                gs,
                            );
                        }
                    }
                    cuda_ops::rad_cuda_rope_yarn_multi_f16(self.ptr_q(), self.d_kv_normed.ptr, mi, n_heads_local as i32, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, d_pos, tc.rope_theta, 0, 1.0f32, gs);
                    let sink_ptr = (lw.attn_sink.ptr as *const f32).add(self.rank * n_heads_local);
                    cuda_ops::rad_cuda_mqa_attn_sink_dspark_multi_f16(
                        self.ptr_q(),
                        mtp.kv_caches[l].k_cache.ptr,
                        self.d_kv_normed.ptr,
                        sink_ptr,
                        self.ptr_attn_out(),
                        n_users as i32,
                        blk as i32,
                        n_heads_local as i32,
                        d_bases,
                        d_pos0,
                        slot_ctx as i32,
                        SW_DEC_SLOT_RING as i32,
                        tc.sliding_window as i32,
                        attn_scale,
                        tc.qk_rope_head_dim as i32,
                        tc.rope_theta,
                        pos_shift,
                        gs,
                    );
                    self.wo_ab_proj(lw, branch_dst0, mi, gs);
                    comm.rdma_ring_enqueue(0, n_bytes, gs);
                    let fuse_ffn_i8 = mi <= 48
                        && (d & 31) == 0
                        && lw.janght_moe.is_some()
                        && lw.shared_w1.is_mxfp8()
                        && use_i4_for(&lw.shared_w1)
                        && lw.shared_w3.is_mxfp8()
                        && use_i4_for(&lw.shared_w3);
                    if fuse_ffn_i8 {
                        cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_i8(self.d_streams.ptr, rs0 as *const c_void, rr0 as *const c_void, self.d_h_coeff.ptr as *const f32, self.d_pre_a.ptr, lw.ffn_norm.ptr, self.d_normed.ptr, self.d_pre_b.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, aux, gs);
                    } else {
                        cuda_ops::rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(self.d_streams.ptr, rs0 as *const c_void, rr0 as *const c_void, lw.hc_ffn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_ffn_fn_i8), lw.hc_ffn_fn_sc.ptr, lw.hc_ffn_base.ptr, lw.hc_ffn_scale.ptr, self.d_pre_a.ptr, lw.ffn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_b.ptr, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                    }
                    let tk = tc.dspark_num_experts_per_tok as i32;
                    self.aux_stream.fork(gs);
                    if fuse_ffn_i8 {
                        cuda_ops::rad_cuda_mhc_coeff_proj_rsqrt_ready(self.d_streams.ptr, lw.hc_ffn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_ffn_fn_i8), lw.hc_ffn_fn_sc.ptr, lw.hc_ffn_base.ptr, lw.hc_ffn_scale.ptr, self.d_h_coeff.ptr, self.d_pre_b.ptr, mi, d as i32, tc.rms_norm_eps, tc.hc_eps, aux);
                    }
                    self.shared_gu_swiglu_proj_prequant(self.d_normed.ptr, lw, self.d_shared_g.ptr, mi, tc.swiglu_limit, true, fuse_ffn_i8, aux);
                    self.exl3_proj_prerot_aux(self.d_shared_g.ptr, &lw.shared_w2, self.d_shared_out.ptr, mi, 0, aux);
                    self.moe_route_layer_prequant(lw, mi, tc.dspark_n_routed_experts as i32, tk, tc.routed_scaling_factor, self.mtp_expert_top_p(), 0, fuse_ffn_i8, gs);
                    self.moe_experts_and_combine(lw, tk, mi, true, branch_dst1, gs);
                    comm.rdma_ring_enqueue(1, n_bytes, gs);
                }
                cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(self.d_streams.ptr, rs1 as *const c_void, rr1 as *const c_void, self.d_h_coeff.ptr as *const f32, self.d_pre_b.ptr, mtp.final_norm.ptr, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                if has_conf {
                    if let Some(ref cw) = mtp.conf_head {
                        self.enqueue_dspark_conf_base(self.d_streams.ptr, self.d_pre_b.ptr, self.d_normed.ptr, cw.ptr, mtp.d_conf_base.ptr, mi, d as i32, gs);
                    }
                }
                if n_steps < blk {
                    let hidx_ptr = (self.d_gather_idx.ptr as *const u8).add(64 * 4) as *const i32;
                    cuda_ops::rad_cuda_gather_rows_f16(self.d_normed.ptr, self.d_branch_out.ptr, hidx_ptr, n_head as i32, d as i32, gs);
                    if use_shortlist {
                        self.draft_head_proj_shortlist(self.d_branch_out.ptr, self.d_logits.ptr, mtp.d_sl_ids.ptr, mtp.d_sl_scores.ptr, n_head as i32, gs);
                    } else {
                        self.draft_head_proj(self.d_branch_out.ptr, self.d_logits.ptr, n_head as i32, gs);
                        cuda_ops::rad_cuda_logits_top2_rows_f16(self.d_logits.ptr, mtp.d_base_top2.ptr, n_head as i32, v_local as i32, gs);
                    }
                } else if use_shortlist {
                    self.draft_head_proj_shortlist(self.d_normed.ptr, self.d_logits.ptr, mtp.d_sl_ids.ptr, mtp.d_sl_scores.ptr, mi, gs);
                } else {
                    self.draft_head_proj(self.d_normed.ptr, self.d_logits.ptr, mi, gs);
                    cuda_ops::rad_cuda_logits_top2_rows_f16(self.d_logits.ptr, mtp.d_base_top2.ptr, mi, v_local as i32, gs);
                }
                if in_graph_mk_multi {
                    let is_d = if self.world > 1 { 1 } else { 0 };
                    for j in 0..n_steps {
                        if use_shortlist {
                            cuda_ops::rad_cuda_markov_shortlist512_multi_graph_step(
                                mtp.d_sl_ids.ptr,
                                mtp.d_sl_scores.ptr,
                                mtp.markov_head_i8.ptr,
                                mtp.markov_head_scale.ptr,
                                mtp.markov_embed.ptr,
                                mtp.d_hfd_f.ptr,
                                mtp.d_hfd_b.ptr,
                                mtp.d_hfd_act.ptr,
                                d_hslot_ptr,
                                mtp.d_mk_state.ptr,
                                mtp.d_sam_sp_table.ptr,
                                offset,
                                mtp.d_mk_cand_loc.ptr,
                                n_users as i32,
                                n_steps as i32,
                                j as i32,
                                v_local as i32,
                                gs,
                            );
                        } else {
                            cuda_ops::rad_cuda_markov_multi_graph_step(
                                self.d_logits.ptr,
                                mtp.markov_head_i8.ptr,
                                mtp.markov_head_scale.ptr,
                                mtp.markov_head_l2.ptr,
                                mtp.d_base_top2.ptr,
                                mtp.markov_embed.ptr,
                                mtp.d_hfd_f.ptr,
                                mtp.d_hfd_b.ptr,
                                mtp.d_hfd_act.ptr,
                                d_hslot_ptr,
                                mtp.d_mk_state.ptr,
                                mtp.d_sam_sp_table.ptr,
                                offset,
                                self.d_arg_vals.ptr,
                                self.d_arg_ids.ptr,
                                mtp.d_mk_cand_loc.ptr,
                                n_users as i32,
                                n_steps as i32,
                                j as i32,
                                v_local as i32,
                                gs,
                            );
                        }
                        if self.world > 1 {
                            comm.rdma_ring_exchange_inline(mtp.d_mk_cand_loc.ptr, mtp.d_mk_cand_peer.ptr, n_users * 8, gs);
                        }
                        cuda_ops::rad_cuda_markov_commit_multi_graph(
                            mtp.d_mk_cand_loc.ptr,
                            mtp.d_mk_cand_peer.ptr,
                            mtp.d_mk_state.ptr,
                            n_users as i32,
                            j as i32,
                            is_d,
                            gs,
                        );
                    }
                }
            })
        }
        .map_err(CudaFail)?;
        if self.mtp_multi_mega_graphs.len() >= 24 {
            self.mtp_multi_mega_graphs.clear();
            Self::trim_host_heap();
        }
        self.mtp_multi_mega_graphs.insert(mkey, g);
        Ok(())
    }

    pub fn draft_dspark_multi(
        &mut self,
        anchors: &[i32],
        slot_bases: &[i32],
        slot_pos: &[i32],
        slot_ctx: usize,
        n_draft: usize,
        comm: &mut Tp2Comm,
    ) -> Result<Vec<Vec<i32>>> {
        let is_b2 = (n_draft & (1usize << 16)) != 0;
        let n_draft = n_draft & 0xffff;
        let n_users = anchors.len();
        let Some(mut mtp) = self.mtp.take() else {
            return Ok(anchors.iter().map(|&a| vec![a]).collect());
        };
        let tc = self.cfg.text_config.clone();
        let d = tc.hidden_size;
        let blk_full = tc.dspark_block_size.max(2).min(8);
        let blk = if multi_c8_blk4() && n_users * blk_full > 32 {
            (32 / n_users.max(1)).max(2).min(blk_full)
        } else if n_users * blk_full > 48 {
            (48 / n_users.max(1)).max(1).min(blk_full)
        } else {
            blk_full
        };
        let n_steps = n_draft.clamp(1, blk);
        let m_tot = n_users * blk;
        let mi = m_tot as i32;
        let n_heads_local = tc.num_attention_heads / self.world;
        let stream: CudaStream = std::ptr::null_mut();
        let attn_scale = 1.0f32 / (tc.head_dim as f32).sqrt();
        let rdma_ptrs = comm.rdma_ptrs();
        let (branch_dst0, branch_dst1) = (rdma_ptrs.map(|(s, _)| s).unwrap_or(self.d_branch_out.ptr), comm.rdma_ptrs_slot(1).map(|(s, _)| s).unwrap_or(self.d_branch_out.ptr));
        static NO_MULTI_GRAPH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let no_graph = *NO_MULTI_GRAPH.get_or_init(|| std::env::var("RAD_NO_MULTI_GRAPH").map(|v| v == "1").unwrap_or(false));
        let use_graph = !no_graph && rdma_ptrs.is_some();
        let v_local = self.head.n;
        let m_rank = tc.dspark_markov_rank.max(1) as i32;
        let offset = (self.rank * v_local) as i32;

        let qnorm_on = dspark_qnorm_enabled();
        let pos_shift = dspark_pos_shift();
        let use_ring_mtp = use_graph && comm.rdma_ring_active();
        let do_l0_dedup_multi = use_ring_mtp && n_users >= 1 && n_users <= 8 && blk >= 3 && (n_users + 1) < m_tot;
        let b2_clean_prefix = is_b2
            && pos_shift == 0
            && n_users >= 1
            && n_users <= 4
            && blk == blk_full
            && slot_pos.iter().all(|&p| p >= blk as i32);
        let mut mr_pos = vec![0i32; m_tot];
        let mut mr_bases = if b2_clean_prefix { vec![0i32; m_tot] } else { Vec::new() };
        let mut mr_pos_b1 = if b2_clean_prefix { vec![0i32; m_tot] } else { Vec::new() };
        for u in 0..n_users {
            let rp = (slot_pos[u] + pos_shift).max(0);
            for j in 0..blk {
                mr_pos[u * blk + j] = rp + j as i32;
                if b2_clean_prefix {
                    mr_bases[u * blk + j] = slot_bases[u];
                    mr_pos_b1[u * blk + j] = slot_pos[u] - blk as i32 + j as i32;
                }
            }
        }
        let base_bytes = unsafe { std::slice::from_raw_parts(slot_bases.as_ptr() as *const u8, n_users * 4) };
        let pos_bytes = unsafe { std::slice::from_raw_parts(mr_pos.as_ptr() as *const u8, m_tot * 4) };
        let pos0_bytes = unsafe { std::slice::from_raw_parts(slot_pos.as_ptr() as *const u8, n_users * 4) };
        let anc_bytes = unsafe { std::slice::from_raw_parts(anchors.as_ptr() as *const u8, n_users * 4) };
        if do_l0_dedup_multi {
            let mut ded_in = Vec::with_capacity(n_users + 1);
            ded_in.extend_from_slice(anchors);
            ded_in.push(tc.dspark_noise_token_id);
            let tok_bytes = unsafe { std::slice::from_raw_parts(ded_in.as_ptr() as *const u8, (n_users + 1) * 4) };
            self.d_tok_ids.copy_from(tok_bytes, Some(stream)).map_err(CudaFail)?;
        } else {
            let mut draft_in = vec![tc.dspark_noise_token_id; m_tot];
            for u in 0..n_users {
                draft_in[u * blk] = anchors[u];
            }
            let tok_bytes = unsafe { std::slice::from_raw_parts(draft_in.as_ptr() as *const u8, m_tot * 4) };
            self.d_tok_ids.copy_from(tok_bytes, Some(stream)).map_err(CudaFail)?;
        }
        let prev_off = MAX_BATCH * 4;
        let hslot_off = (MAX_BATCH + 32) * 4;
        let sptok_off = (MAX_BATCH + 64) * 4;
        let spbst_off = (MAX_BATCH + 96) * 4;
        let b1_tok_off = (MAX_BATCH + 128) * 4;
        let hfd_slots_vec: Vec<i32> = slot_bases
            .iter()
            .map(|&b| ((b as usize) / slot_ctx.max(1)).min(mtp.hfd_slots.saturating_sub(1)) as i32)
            .collect();
        let hslot_bytes = unsafe { std::slice::from_raw_parts(hfd_slots_vec.as_ptr() as *const u8, n_users * 4) };
        self.d_tok_ids.copy_from_offset(prev_off, anc_bytes, Some(stream)).map_err(CudaFail)?;
        self.d_tok_ids.copy_from_offset(hslot_off, hslot_bytes, Some(stream)).map_err(CudaFail)?;
        self.d_multi_bases.copy_from(base_bytes, Some(stream)).map_err(CudaFail)?;
        self.d_multi_pos.copy_from(pos_bytes, Some(stream)).map_err(CudaFail)?;
        if b2_clean_prefix {
            let exp_bytes = unsafe { std::slice::from_raw_parts(mr_bases.as_ptr() as *const u8, m_tot * 4) };
            let b1p_bytes = unsafe { std::slice::from_raw_parts(mr_pos_b1.as_ptr() as *const u8, m_tot * 4) };
            self.d_multi_bases.copy_from_offset(64 * 4, exp_bytes, Some(stream)).map_err(CudaFail)?;
            self.d_multi_pos.copy_from_offset(64 * 4, b1p_bytes, Some(stream)).map_err(CudaFail)?;
        }
        self.d_gather_idx.copy_from(pos0_bytes, Some(stream)).map_err(CudaFail)?;

        let d_bases = self.d_multi_bases.ptr as *const i32;
        let d_bases_exp = unsafe { (self.d_multi_bases.ptr as *const u8).add(64 * 4) as *const i32 };
        let d_pos = self.d_multi_pos.ptr as *const i32;
        let d_pos_b1 = unsafe { (self.d_multi_pos.ptr as *const u8).add(64 * 4) as *const i32 };
        let d_pos0 = self.d_gather_idx.ptr as *const i32;
        let d_prev_ptr = unsafe { (self.d_tok_ids.ptr as *const u8).add(prev_off) as *const i32 };
        let d_hslot_ptr = unsafe { (self.d_tok_ids.ptr as *const u8).add(hslot_off) as *const i32 };
        let d_sptok_ptr = unsafe { (self.d_tok_ids.ptr as *const u8).add(sptok_off) as *const i32 };
        let d_spbst_ptr = unsafe { (self.d_tok_ids.ptr as *const u8).add(spbst_off) as *const f32 };
        let d_b1_tok_ptr = unsafe { (self.d_tok_ids.ptr as *const u8).add(b1_tok_off) as *const i32 };

        if !do_l0_dedup_multi && !b2_clean_prefix {
            unsafe {
                self.embed_to_mhc(self.d_tok_ids.ptr as *const i32, self.d_streams.ptr, mi, stream);
            }
        }

        let n_head = n_users * n_steps;
        let has_conf = mtp.conf_head.is_some() && m_tot <= 64;
        let allow_multi_sl = std::env::var("RAD_MULTI_SHORTLIST").map(|v| v == "1").unwrap_or(false);
        let use_shortlist = allow_multi_sl && self.use_draft_shortlist() && n_head <= 64;
        let in_graph_mk_multi = use_ring_mtp && m_rank == 256 && n_users <= 8 && n_steps <= 8;
        let mut init_sp_ctxs = [[-1i32; 4]; 8];
        let mut init_sp_lens = [0usize; 8];
        if use_ring_mtp {
            if n_steps < blk {
                let mut head_idx = Vec::with_capacity(n_head);
                for u in 0..n_users {
                    for j in 0..n_steps {
                        head_idx.push((u * blk + j) as i32);
                    }
                }
                let hbytes = unsafe { std::slice::from_raw_parts(head_idx.as_ptr() as *const u8, n_head * 4) };
                self.d_gather_idx.copy_from_offset(64 * 4, hbytes, Some(stream)).map_err(CudaFail)?;
            }
            if in_graph_mk_multi {
                let tbl_sz = std::mem::size_of::<RadSamSpTable>();
                let slots_u: Vec<usize> = hfd_slots_vec
                    .iter()
                    .map(|&s| (s as usize).min(MAX_KV_SLOTS - 1))
                    .collect();
                let hdr_bytes = 4 + n_users * 28;
                let cap_toks = (512 - hdr_bytes) / 4;
                let mut pkt = [0u8; 512];
                if self.rank == 0 {
                    let mut used_toks = 0usize;
                    let mut fallback_mask = 0u8;
                    for u in 0..n_users {
                        let su = slots_u[u];
                        let hist = self.multi_histories.get(u).map(|v| v.as_slice()).unwrap_or(&[]);
                        let cur_len = (slot_pos[u].max(0) as usize).max(hist.len());
                        let (sctx, slen) = init_sp_ctx(hist, &[anchors[u]]);
                        let mo = 4 + u * 28;
                        for k in 0..4 {
                            pkt[mo + k * 4..mo + k * 4 + 4].copy_from_slice(&sctx[k].to_le_bytes());
                        }
                        pkt[mo + 16..mo + 20].copy_from_slice(&slen.to_le_bytes());
                        pkt[mo + 20..mo + 24].copy_from_slice(&(cur_len as u32).to_le_bytes());
                        if is_b2 {
                            pkt[mo + 24..mo + 26].copy_from_slice(&0u16.to_le_bytes());
                            if b2_clean_prefix {
                                let base_po = hdr_bytes + u * blk * 4;
                                if hist.len() >= blk {
                                    let st_b1 = hist.len() - blk;
                                    for j in 0..blk {
                                        pkt[base_po + j * 4..base_po + j * 4 + 4].copy_from_slice(&hist[st_b1 + j].to_le_bytes());
                                    }
                                } else {
                                    for j in 0..blk {
                                        pkt[base_po + j * 4..base_po + j * 4 + 4].copy_from_slice(&anchors[u].to_le_bytes());
                                    }
                                }
                            }
                        } else {
                            let dup = slots_u[..u].contains(&su);
                            let delta_opt = if dup {
                                None
                            } else {
                                self.sam_sp_slots[su].can_apply_delta(hist, cur_len, cap_toks.saturating_sub(used_toks))
                            };
                            if let Some(delta) = delta_opt {
                                pkt[mo + 24..mo + 26].copy_from_slice(&(delta as u16).to_le_bytes());
                                let tail_start = hist.len() - delta;
                                for j in 0..delta {
                                    let po = hdr_bytes + (used_toks + j) * 4;
                                    pkt[po..po + 4].copy_from_slice(&hist[tail_start + j].to_le_bytes());
                                }
                                used_toks += delta;
                            } else {
                                fallback_mask |= 1u8 << u;
                                let tail_n = hist.len().min(771);
                                pkt[mo + 24..mo + 26].copy_from_slice(&(tail_n as u16).to_le_bytes());
                            }
                        }
                    }
                    pkt[0] = fallback_mask;
                    pkt[1] = used_toks as u8;
                }
                comm.bcast_small_rdma(0, &mut pkt)?;
                if b2_clean_prefix {
                    self.d_tok_ids.copy_from_offset(b1_tok_off, &pkt[hdr_bytes..hdr_bytes + m_tot * 4], Some(stream)).map_err(CudaFail)?;
                }
                let fallback_mask = pkt[0];
                let mut cur_lens = [0usize; 8];
                let mut u_cnts = [0usize; 8];
                let mut tot_fb_toks = 0usize;
                unsafe {
                    let st = &mut *(mtp.d_mk_state.ptr as *mut RadMarkovMultiState);
                    for u in 0..n_users {
                        let mo = 4 + u * 28;
                        st.cur_tok[u] = anchors[u];
                        st.cur_sp_tok[u] = -1;
                        st.cur_sp_boost[u] = 0.0f32;
                        for j in 0..n_steps {
                            std::ptr::write_volatile(&mut st.out_tok[u][j], -1i32);
                        }
                        for k in 0..4 {
                            let v = i32::from_le_bytes([
                                pkt[mo + k * 4],
                                pkt[mo + k * 4 + 1],
                                pkt[mo + k * 4 + 2],
                                pkt[mo + k * 4 + 3],
                            ]);
                            st.sp_ctx[u][k] = v;
                            init_sp_ctxs[u][k] = v;
                        }
                        let sl = i32::from_le_bytes([
                            pkt[mo + 16],
                            pkt[mo + 17],
                            pkt[mo + 18],
                            pkt[mo + 19],
                        ]);
                        st.sp_ctx_len[u] = sl;
                        init_sp_lens[u] = (sl.max(0) as usize).min(4);
                        cur_lens[u] = u32::from_le_bytes([
                            pkt[mo + 20],
                            pkt[mo + 21],
                            pkt[mo + 22],
                            pkt[mo + 23],
                        ]) as usize;
                        u_cnts[u] = u16::from_le_bytes([pkt[mo + 24], pkt[mo + 25]]) as usize;
                        if !is_b2 && (fallback_mask & (1u8 << u)) != 0 {
                            tot_fb_toks += u_cnts[u].min(771);
                        }
                    }
                }
                let mut fb_buf = if !is_b2 && tot_fb_toks > 0 {
                    vec![0u8; tot_fb_toks * 4]
                } else {
                    Vec::new()
                };
                if !is_b2 && tot_fb_toks > 0 {
                    if self.rank == 0 {
                        let mut off = 0usize;
                        for u in 0..n_users {
                            if (fallback_mask & (1u8 << u)) != 0 {
                                let hist = self.multi_histories.get(u).map(|v| v.as_slice()).unwrap_or(&[]);
                                let tn = u_cnts[u].min(771).min(hist.len());
                                let st = hist.len() - tn;
                                for j in 0..tn {
                                    fb_buf[off..off + 4].copy_from_slice(&hist[st + j].to_le_bytes());
                                    off += 4;
                                }
                            }
                        }
                    }
                    comm.bcast_small_rdma(0, &mut fb_buf)?;
                }
                let sp_base_ptr = mtp.d_sam_sp_table.ptr as *mut RadSamSpTable;
                let sp_bytes = mtp.d_sam_sp_table.as_bytes_mut();
                if is_b2 {
                    for u in 0..n_users {
                        let su = slots_u[u];
                        let cur_gen = self.sam_sp_slots[su].gen;
                        if self.sam_sp_gpu_slot[u] != Some((su, cur_gen)) {
                            self.sam_sp_slots[su].copy_to_slice(&mut sp_bytes[u * tbl_sz..(u + 1) * tbl_sz]);
                            self.sam_sp_gpu_slot[u] = Some((su, cur_gen));
                        }
                    }
                } else {
                    let mut delta_off = 0usize;
                    let mut fb_off = 0usize;
                    let mut tmp_toks = Vec::with_capacity(771);
                    for u in 0..n_users {
                        let su = slots_u[u];
                        let prev_gen = self.sam_sp_slots[su].gen;
                        let mut used_delta = false;
                        if (fallback_mask & (1u8 << u)) == 0 {
                            let nd = u_cnts[u].min(cap_toks.saturating_sub(delta_off));
                            tmp_toks.clear();
                            for j in 0..nd {
                                let po = hdr_bytes + (delta_off + j) * 4;
                                tmp_toks.push(i32::from_le_bytes([pkt[po], pkt[po + 1], pkt[po + 2], pkt[po + 3]]));
                            }
                            delta_off += nd;
                            self.sam_sp_slots[su].apply_delta(&tmp_toks, cur_lens[u]);
                            used_delta = true;
                        } else {
                            let tn = u_cnts[u].min(771);
                            tmp_toks.clear();
                            for _ in 0..tn {
                                if fb_off + 4 <= fb_buf.len() {
                                    tmp_toks.push(i32::from_le_bytes([
                                        fb_buf[fb_off],
                                        fb_buf[fb_off + 1],
                                        fb_buf[fb_off + 2],
                                        fb_buf[fb_off + 3],
                                    ]));
                                    fb_off += 4;
                                }
                            }
                            self.sam_sp_slots[su].rebuild_from_slice(&tmp_toks, cur_lens[u]);
                        }
                        if used_delta
                            && !self.sam_sp_slots[su].full_dirty
                            && self.sam_sp_gpu_slot[u] == Some((su, prev_gen))
                        {
                            let dst_tbl = unsafe { &mut *sp_base_ptr.add(u) };
                            self.sam_sp_slots[su].copy_delta_to_table(dst_tbl);
                        } else {
                            self.sam_sp_slots[su].copy_to_slice(&mut sp_bytes[u * tbl_sz..(u + 1) * tbl_sz]);
                        }
                        self.sam_sp_gpu_slot[u] = Some((su, self.sam_sp_slots[su].gen));
                    }
                }
                if !is_b2 && self.rank == self.engram_host_rank {
                    if let Some(ref eh) = self.engram_host {
                        let mut w_ctx = Vec::with_capacity(n_users);
                        for u in 0..n_users {
                            let slen = init_sp_lens[u];
                            let mut c = [-1i32; 4];
                            for back in 0..4usize {
                                if slen > back {
                                    c[back] = init_sp_ctxs[u][slen - 1 - back];
                                }
                            }
                            w_ctx.push(c);
                        }
                        eh.warm_table0_only_ctx(&w_ctx);
                    }
                }
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            } else {
                let mut sp_pkt = vec![0u8; n_users * 8];
                if self.rank == 0 {
                    for u in 0..n_users {
                        let one = [anchors[u]];
                        let (st, sb) = if let Some(hist) = self.multi_histories.get(u) {
                            sam_soft_prior_lookup(hist, &one)
                        } else {
                            (-1, 0.0f32)
                        };
                        sp_pkt[u * 8..u * 8 + 4].copy_from_slice(&st.to_le_bytes());
                        sp_pkt[u * 8 + 4..u * 8 + 8].copy_from_slice(&sb.to_bits().to_le_bytes());
                    }
                }
                comm.bcast_small_rdma(0, &mut sp_pkt)?;
                let mut sp_toks = Vec::with_capacity(n_users);
                let mut sp_bsts = Vec::with_capacity(n_users);
                for u in 0..n_users {
                    sp_toks.push(i32::from_le_bytes([sp_pkt[u * 8], sp_pkt[u * 8 + 1], sp_pkt[u * 8 + 2], sp_pkt[u * 8 + 3]]));
                    sp_bsts.push(f32::from_bits(u32::from_le_bytes([sp_pkt[u * 8 + 4], sp_pkt[u * 8 + 5], sp_pkt[u * 8 + 6], sp_pkt[u * 8 + 7]])));
                }
                let spt_b = unsafe { std::slice::from_raw_parts(sp_toks.as_ptr() as *const u8, n_users * 4) };
                let spb_b = unsafe { std::slice::from_raw_parts(sp_bsts.as_ptr() as *const u8, n_users * 4) };
                self.d_tok_ids.copy_from_offset(sptok_off, spt_b, Some(stream)).map_err(CudaFail)?;
                self.d_tok_ids.copy_from_offset(spbst_off, spb_b, Some(stream)).map_err(CudaFail)?;
                if b2_clean_prefix {
                    let mut b1_buf = vec![0u8; m_tot * 4];
                    if self.rank == 0 {
                        for u in 0..n_users {
                            let hist = self.multi_histories.get(u).map(|v| v.as_slice()).unwrap_or(&[]);
                            if hist.len() >= blk {
                                let st_b1 = hist.len() - blk;
                                for j in 0..blk {
                                    let o = (u * blk + j) * 4;
                                    b1_buf[o..o + 4].copy_from_slice(&hist[st_b1 + j].to_le_bytes());
                                }
                            } else {
                                for j in 0..blk {
                                    let o = (u * blk + j) * 4;
                                    b1_buf[o..o + 4].copy_from_slice(&anchors[u].to_le_bytes());
                                }
                            }
                        }
                    }
                    comm.bcast_small_rdma(0, &mut b1_buf)?;
                    self.d_tok_ids.copy_from_offset(b1_tok_off, &b1_buf, Some(stream)).map_err(CudaFail)?;
                }
            }

            let mkey = (n_users, n_steps, slot_ctx, use_shortlist, b2_clean_prefix);
            self.capture_mtp_multi_mega_graph(&mtp, n_users, n_steps, blk, slot_ctx, b2_clean_prefix, comm)?;
            self.mtp_multi_mega_graphs.get(&mkey).unwrap().launch_on(stream).map_err(CudaFail)?;
        } else {
        if b2_clean_prefix {
            let mut b1_buf = vec![0u8; m_tot * 4];
            if self.rank == 0 {
                for u in 0..n_users {
                    let hist = self.multi_histories.get(u).map(|v| v.as_slice()).unwrap_or(&[]);
                    if hist.len() >= blk {
                        let st_b1 = hist.len() - blk;
                        for j in 0..blk {
                            let o = (u * blk + j) * 4;
                            b1_buf[o..o + 4].copy_from_slice(&hist[st_b1 + j].to_le_bytes());
                        }
                    } else {
                        for j in 0..blk {
                            let o = (u * blk + j) * 4;
                            b1_buf[o..o + 4].copy_from_slice(&anchors[u].to_le_bytes());
                        }
                    }
                }
            }
            comm.bcast_small_rdma(0, &mut b1_buf)?;
            self.d_tok_ids.copy_from_offset(b1_tok_off, &b1_buf, Some(stream)).map_err(CudaFail)?;
            unsafe {
                self.embed_to_mhc(d_b1_tok_ptr, self.d_streams.ptr, mi, stream);
            }
            let mut prev_b2: Option<(*const c_void, *const c_void)> = None;
            for l in 0..mtp.layers.len() {
                let lw = &mtp.layers[l];
                if l + 1 == mtp.layers.len() {
                    unsafe {
                        if let Some((b_self2, b_peer2)) = prev_b2 {
                            cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(self.d_streams.ptr, b_self2, b_peer2, self.d_h_coeff.ptr as *const f32, self.d_pre_b.ptr, lw.attn_norm.ptr, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, stream);
                        } else {
                            cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_attn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8), lw.hc_attn_fn_sc.ptr, lw.hc_attn_base.ptr, lw.hc_attn_scale.ptr, std::ptr::null(), lw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, self.d_normed.ptr, mi, d as i32, tc.rms_norm_eps, tc.hc_eps, stream);
                        }
                        self.exl3_proj(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, mi, 0, stream);
                        cuda_ops::rad_cuda_kv_norm_rope_scatter_multi_f16(self.d_kv.ptr, lw.kv_norm.ptr, mtp.kv_caches[l].k_cache.ptr, mi, d_bases_exp, d_pos_b1, slot_ctx as i32, SW_DEC_SLOT_RING as i32, tc.head_dim as i32, tc.qk_rope_head_dim as i32, tc.rope_theta, 0, tc.rms_norm_eps, stream);
                    }
                } else {
                    unsafe {
                        if let Some((b_self2, b_peer2)) = prev_b2 {
                            cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(self.d_streams.ptr, b_self2, b_peer2, self.d_h_coeff.ptr as *const f32, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.hc_eps, stream);
                        }
                        let prev_pre = if l == 0 { std::ptr::null() } else { self.d_pre_b.ptr as *const c_void };
                        cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_attn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8), lw.hc_attn_fn_sc.ptr, lw.hc_attn_base.ptr, lw.hc_attn_scale.ptr, prev_pre, lw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, self.d_normed.ptr, mi, d as i32, tc.rms_norm_eps, tc.hc_eps, stream);
                        self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, mi, 0, stream);
                        cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_q_lora.ptr, lw.q_norm.ptr, self.d_q_normed.ptr, mi, tc.q_lora_rank as i32, tc.rms_norm_eps, stream);
                        self.exl3_proj(self.d_q_normed.ptr, &lw.wq_b, self.ptr_q(), mi, 0, stream);
                        if qnorm_on {
                            cuda_ops::rad_cuda_rms_norm_unit_f16(self.ptr_q(), mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, stream);
                        }
                        self.exl3_proj(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, mi, 0, stream);
                        cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, mi, tc.head_dim as i32, tc.rms_norm_eps, stream);
                        cuda_ops::rad_cuda_rope_yarn_multi_f16(self.ptr_q(), self.d_kv_normed.ptr, mi, n_heads_local as i32, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, d_pos_b1, tc.rope_theta, 0, 1.0f32, stream);
                        cuda_ops::rad_cuda_kv_scatter_multi_f16(self.d_kv_normed.ptr, mtp.kv_caches[l].k_cache.ptr, mi, d_bases_exp, d_pos_b1, slot_ctx as i32, SW_DEC_SLOT_RING as i32, tc.head_dim as i32, stream);
                        let sink_ptr = (lw.attn_sink.ptr as *const f32).add(self.rank * n_heads_local);
                        cuda_ops::rad_cuda_mqa_attn_sink_causal_multi_f16(self.ptr_q(), mtp.kv_caches[l].k_cache.ptr, std::ptr::null(), sink_ptr, self.ptr_attn_out(), mi, n_heads_local as i32, d_bases_exp, d_pos_b1, slot_ctx as i32, SW_DEC_SLOT_RING as i32, tc.sliding_window as i32, 0, attn_scale, tc.qk_rope_head_dim as i32, tc.rope_theta, 0, stream);
                        self.wo_ab_proj(lw, branch_dst0, mi, stream);
                    }
                    let pf0 = Some((mtp.layers[l].shared_w1.trellis.ptr as *const c_void, mtp.layers[l].shared_w1.trellis.len));
                    let (b_self, b_peer) = self.exchange_branch_slot_pf(m_tot, 0, pf0, comm)?;
                    unsafe {
                        cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(self.d_streams.ptr, b_self, b_peer, self.d_h_coeff.ptr as *const f32, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.hc_eps, stream);
                        cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_ffn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_ffn_fn_i8), lw.hc_ffn_fn_sc.ptr, lw.hc_ffn_base.ptr, lw.hc_ffn_scale.ptr, self.d_pre_a.ptr, lw.ffn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_b.ptr, self.d_normed.ptr, mi, d as i32, tc.rms_norm_eps, tc.hc_eps, stream);
                        let tk = tc.dspark_num_experts_per_tok as i32;
                        cuda_ops::rad_cuda_moe_route_sqrtsoftplus(self.d_normed.ptr, lw.gate_w.ptr, lw.gate_bias.ptr, self.d_gate_raw.ptr, self.d_gate_sel.ptr, self.d_topk_ids.ptr, self.d_topk_weights.ptr, mi, tc.dspark_n_routed_experts as i32, d as i32, tk, tc.routed_scaling_factor, stream);
                        self.exl3_proj(self.d_normed.ptr, &lw.shared_w1, self.d_shared_g.ptr, mi, 0, stream);
                        self.exl3_proj_swiglu(self.d_normed.ptr, &lw.shared_w3, self.d_shared_g.ptr, lw.shared_w2.suh_or_null(), self.d_shared_g.ptr, mi, tc.swiglu_limit, stream);
                        self.exl3_proj_prerot(self.d_shared_g.ptr, &lw.shared_w2, self.d_shared_out.ptr, mi, 0, stream);
                        self.moe_experts_and_combine(lw, tk, mi, false, branch_dst1, stream);
                    }
                    let pf1 = Some((mtp.layers[l + 1].wq_a.trellis.ptr as *const c_void, mtp.layers[l + 1].wq_a.trellis.len));
                    prev_b2 = Some(self.exchange_branch_slot_pf(m_tot, 1, pf1, comm)?);
                }
            }
            unsafe {
                self.embed_to_mhc(self.d_tok_ids.ptr as *const i32, self.d_streams.ptr, mi, stream);
            }
        }
        let u_blk_key = (n_users << 4) | blk;
        for l in 0..mtp.layers.len() {
            if use_graph {
                let gkey = (l, u_blk_key, slot_ctx);
                if !self.mtp_multi_attn_graphs.contains_key(&gkey) {
                    let (rs, rr) = comm.rdma_ptrs_slot(1).unwrap();
                    let g = unsafe {
                        CudaCapturedGraph::capture(|gs| {
                            let lw = &mtp.layers[l];
                            let aux = self.aux_stream.stream;
                            if l > 0 {
                                cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(self.d_streams.ptr, rs, rr, self.d_h_coeff.ptr as *const f32, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.hc_eps, gs);
                            }
                            let prev_pre = if l == 0 { std::ptr::null() } else { self.d_pre_b.ptr as *const c_void };
                            cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_attn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8), lw.hc_attn_fn_sc.ptr, lw.hc_attn_base.ptr, lw.hc_attn_scale.ptr, prev_pre, lw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, self.d_normed.ptr, mi, d as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                            let dual_ok = self.qkv_a_dual_proj(self.d_normed.ptr, lw, self.d_q_lora.ptr, self.d_kv.ptr, mi, gs);
                            self.aux_stream.fork(gs);
                            if !dual_ok {
                                self.exl3_proj_aux(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, mi, 0, aux);
                            }
                            cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, mi, tc.head_dim as i32, tc.rms_norm_eps, aux);
                            if !dual_ok {
                                self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, mi, 0, gs);
                            }
                            self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.ptr_q(), mi, gs);
                            if qnorm_on {
                                cuda_ops::rad_cuda_rms_norm_unit_f16(self.ptr_q(), mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, gs);
                            }
                            self.aux_stream.join(gs);
                            cuda_ops::rad_cuda_rope_yarn_multi_f16(self.ptr_q(), self.d_kv_normed.ptr, mi, n_heads_local as i32, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, d_pos, tc.rope_theta, 0, 1.0f32, gs);
                            let sink_ptr = (lw.attn_sink.ptr as *const f32).add(self.rank * n_heads_local);
                            cuda_ops::rad_cuda_mqa_attn_sink_dspark_multi_f16(
                                self.ptr_q(),
                                mtp.kv_caches[l].k_cache.ptr,
                                self.d_kv_normed.ptr,
                                sink_ptr,
                                self.ptr_attn_out(),
                                n_users as i32,
                                blk as i32,
                                n_heads_local as i32,
                                d_bases,
                                d_pos0,
                                slot_ctx as i32,
                                SW_DEC_SLOT_RING as i32,
                                tc.sliding_window as i32,
                                attn_scale,
                                tc.qk_rope_head_dim as i32,
                                tc.rope_theta,
                                pos_shift,
                                gs,
                            );
                            self.wo_ab_proj(lw, branch_dst0, mi, gs);
                        })
                    }
                    .map_err(CudaFail)?;
                    self.mtp_multi_attn_graphs.insert(gkey, g);
                }
                self.mtp_multi_attn_graphs.get(&gkey).unwrap().launch_on(stream).map_err(CudaFail)?;
            } else {
                unsafe {
                    let lw = &mtp.layers[l];
                    let prev_pre = if l == 0 { std::ptr::null() } else { self.d_pre_b.ptr as *const c_void };
                    cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_attn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8), lw.hc_attn_fn_sc.ptr, lw.hc_attn_base.ptr, lw.hc_attn_scale.ptr, prev_pre, lw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, self.d_normed.ptr, mi, d as i32, tc.rms_norm_eps, tc.hc_eps, stream);
                    self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, mi, 0, stream);
                    cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_q_lora.ptr, lw.q_norm.ptr, self.d_q_normed.ptr, mi, tc.q_lora_rank as i32, tc.rms_norm_eps, stream);
                    self.exl3_proj(self.d_q_normed.ptr, &lw.wq_b, self.ptr_q(), mi, 0, stream);
                    if qnorm_on {
                        cuda_ops::rad_cuda_rms_norm_unit_f16(self.ptr_q(), mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, stream);
                    }
                    self.exl3_proj(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, mi, 0, stream);
                    cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, mi, tc.head_dim as i32, tc.rms_norm_eps, stream);
                    cuda_ops::rad_cuda_rope_yarn_multi_f16(self.ptr_q(), self.d_kv_normed.ptr, mi, n_heads_local as i32, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, d_pos, tc.rope_theta, 0, 1.0f32, stream);
                    let sink_ptr = (lw.attn_sink.ptr as *const f32).add(self.rank * n_heads_local);
                    cuda_ops::rad_cuda_mqa_attn_sink_dspark_multi_f16(
                        self.ptr_q(),
                        mtp.kv_caches[l].k_cache.ptr,
                        self.d_kv_normed.ptr,
                        sink_ptr,
                        self.ptr_attn_out(),
                        n_users as i32,
                        blk as i32,
                        n_heads_local as i32,
                        d_bases,
                        d_pos0,
                        slot_ctx as i32,
                        SW_DEC_SLOT_RING as i32,
                        tc.sliding_window as i32,
                        attn_scale,
                        tc.qk_rope_head_dim as i32,
                        tc.rope_theta,
                        pos_shift,
                        stream,
                    );
                    self.wo_ab_proj(lw, branch_dst0, mi, stream);
                }
            }
            let pf0 = Some((mtp.layers[l].shared_w1.trellis.ptr as *const c_void, mtp.layers[l].shared_w1.trellis.len));
            let (b_self, b_peer) = self.exchange_branch_slot_pf(m_tot, 0, pf0, comm)?;
            if use_graph {
                let fkey = (l, u_blk_key);
                if !self.mtp_multi_ffn_graphs.contains_key(&fkey) {
                    let g = unsafe {
                        CudaCapturedGraph::capture(|gs| {
                            let lw = &mtp.layers[l];
                            let aux = self.aux_stream.stream;
                            cuda_ops::rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(self.d_streams.ptr, b_self, b_peer, lw.hc_ffn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_ffn_fn_i8), lw.hc_ffn_fn_sc.ptr, lw.hc_ffn_base.ptr, lw.hc_ffn_scale.ptr, self.d_pre_a.ptr, lw.ffn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_b.ptr, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                            let tk = tc.dspark_num_experts_per_tok as i32;
                            self.aux_stream.fork(gs);
                            self.shared_gu_swiglu_proj(self.d_normed.ptr, lw, self.d_shared_g.ptr, mi, tc.swiglu_limit, true, aux);
                            self.exl3_proj_prerot_aux(self.d_shared_g.ptr, &lw.shared_w2, self.d_shared_out.ptr, mi, 0, aux);
                            self.moe_route_layer(lw, mi, tc.dspark_n_routed_experts as i32, tk, tc.routed_scaling_factor, self.mtp_expert_top_p(), 0, gs);
                            self.moe_experts_and_combine(lw, tk, mi, true, branch_dst1, gs);
                        })
                    }
                    .map_err(CudaFail)?;
                    self.mtp_multi_ffn_graphs.insert(fkey, g);
                }
                self.mtp_multi_ffn_graphs.get(&fkey).unwrap().launch_on(stream).map_err(CudaFail)?;
            } else {
                unsafe {
                    let lw = &mtp.layers[l];
                    cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(self.d_streams.ptr, b_self, b_peer, self.d_h_coeff.ptr as *const f32, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.hc_eps, stream);
                    cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_ffn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_ffn_fn_i8), lw.hc_ffn_fn_sc.ptr, lw.hc_ffn_base.ptr, lw.hc_ffn_scale.ptr, self.d_pre_a.ptr, lw.ffn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_b.ptr, self.d_normed.ptr, mi, d as i32, tc.rms_norm_eps, tc.hc_eps, stream);
                    let tk = tc.dspark_num_experts_per_tok as i32;
                    cuda_ops::rad_cuda_moe_route_sqrtsoftplus(self.d_normed.ptr, lw.gate_w.ptr, lw.gate_bias.ptr, self.d_gate_raw.ptr, self.d_gate_sel.ptr, self.d_topk_ids.ptr, self.d_topk_weights.ptr, mi, tc.dspark_n_routed_experts as i32, d as i32, tk, tc.routed_scaling_factor, stream);
                    self.exl3_proj(self.d_normed.ptr, &lw.shared_w1, self.d_shared_g.ptr, mi, 0, stream);
                    self.exl3_proj_swiglu(self.d_normed.ptr, &lw.shared_w3, self.d_shared_g.ptr, lw.shared_w2.suh_or_null(), self.d_shared_g.ptr, mi, tc.swiglu_limit, stream);
                    self.exl3_proj_prerot(self.d_shared_g.ptr, &lw.shared_w2, self.d_shared_out.ptr, mi, 0, stream);
                    self.moe_experts_and_combine(lw, tk, mi, false, branch_dst1, stream);
                }
            }
            let pf1 = if l + 1 < mtp.layers.len() {
                Some((mtp.layers[l + 1].wq_a.trellis.ptr as *const c_void, mtp.layers[l + 1].wq_a.trellis.len))
            } else {
                None
            };
            let (b_self2, b_peer2) = self.exchange_branch_slot_pf(m_tot, 1, pf1, comm)?;
            if !use_graph {
                unsafe {
                    if l + 1 == mtp.layers.len() {
                        cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(self.d_streams.ptr, b_self2, b_peer2, self.d_h_coeff.ptr as *const f32, self.d_pre_b.ptr, mtp.final_norm.ptr, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, stream);
                    } else {
                        cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(self.d_streams.ptr, b_self2, b_peer2, self.d_h_coeff.ptr as *const f32, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.hc_eps, stream);
                    }
                }
            }
        }

        if n_steps < blk {
            let mut head_idx = Vec::with_capacity(n_head);
            for u in 0..n_users {
                for j in 0..n_steps {
                    head_idx.push((u * blk + j) as i32);
                }
            }
            let hbytes = unsafe { std::slice::from_raw_parts(head_idx.as_ptr() as *const u8, n_head * 4) };
            self.d_gather_idx.copy_from(hbytes, Some(stream)).map_err(CudaFail)?;
        }
        if use_graph {
            let hkey = (u_blk_key, n_steps);
            if !self.mtp_multi_head_graphs.contains_key(&hkey) {
                let (rs, rr) = comm.rdma_ptrs_slot(1).unwrap();
                let g = unsafe {
                    CudaCapturedGraph::capture(|gs| {
                        cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(self.d_streams.ptr, rs, rr, self.d_h_coeff.ptr as *const f32, self.d_pre_b.ptr, mtp.final_norm.ptr, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                        if has_conf {
                            if let Some(ref cw) = mtp.conf_head {
                                self.enqueue_dspark_conf_base(self.d_streams.ptr, self.d_pre_b.ptr, self.d_normed.ptr, cw.ptr, mtp.d_conf_base.ptr, mi, d as i32, gs);
                            }
                        }
                        if n_steps < blk {
                            cuda_ops::rad_cuda_gather_rows_f16(self.d_normed.ptr, self.d_branch_out.ptr, self.d_gather_idx.ptr as *const i32, n_head as i32, d as i32, gs);
                            if use_shortlist {
                                self.draft_head_proj_shortlist(self.d_branch_out.ptr, self.d_logits.ptr, mtp.d_sl_ids.ptr, mtp.d_sl_scores.ptr, n_head as i32, gs);
                            } else {
                                self.draft_head_proj(self.d_branch_out.ptr, self.d_logits.ptr, n_head as i32, gs);
                                cuda_ops::rad_cuda_logits_top2_rows_f16(self.d_logits.ptr, mtp.d_base_top2.ptr, n_head as i32, v_local as i32, gs);
                            }
                        } else if use_shortlist {
                            self.draft_head_proj_shortlist(self.d_normed.ptr, self.d_logits.ptr, mtp.d_sl_ids.ptr, mtp.d_sl_scores.ptr, mi, gs);
                        } else {
                            self.draft_head_proj(self.d_normed.ptr, self.d_logits.ptr, mi, gs);
                            cuda_ops::rad_cuda_logits_top2_rows_f16(self.d_logits.ptr, mtp.d_base_top2.ptr, mi, v_local as i32, gs);
                        }
                    })
                }
                .map_err(CudaFail)?;
                self.mtp_multi_head_graphs.insert(hkey, g);
            }
            self.mtp_multi_head_graphs.get(&hkey).unwrap().launch_on(stream).map_err(CudaFail)?;
        } else {
            unsafe {
                if has_conf {
                    if let Some(ref cw) = mtp.conf_head {
                        self.enqueue_dspark_conf_base(self.d_streams.ptr, self.d_pre_b.ptr, self.d_normed.ptr, cw.ptr, mtp.d_conf_base.ptr, mi, d as i32, stream);
                    }
                }
                if n_steps < blk {
                    cuda_ops::rad_cuda_gather_rows_f16(self.d_normed.ptr, self.d_branch_out.ptr, self.d_gather_idx.ptr as *const i32, n_head as i32, d as i32, stream);
                    if use_shortlist {
                        self.draft_head_proj_shortlist(self.d_branch_out.ptr, self.d_logits.ptr, mtp.d_sl_ids.ptr, mtp.d_sl_scores.ptr, n_head as i32, stream);
                    } else {
                        self.draft_head_proj(self.d_branch_out.ptr, self.d_logits.ptr, n_head as i32, stream);
                        cuda_ops::rad_cuda_logits_top2_rows_f16(self.d_logits.ptr, mtp.d_base_top2.ptr, n_head as i32, v_local as i32, stream);
                    }
                } else if use_shortlist {
                    self.draft_head_proj_shortlist(self.d_normed.ptr, self.d_logits.ptr, mtp.d_sl_ids.ptr, mtp.d_sl_scores.ptr, mi, stream);
                } else {
                    self.draft_head_proj(self.d_normed.ptr, self.d_logits.ptr, mi, stream);
                    cuda_ops::rad_cuda_logits_top2_rows_f16(self.d_logits.ptr, mtp.d_base_top2.ptr, mi, v_local as i32, stream);
                }
            }
        }
        }

        let mut outs: Vec<Vec<i32>> = anchors.iter().map(|&a| {
            let mut v = Vec::with_capacity(n_steps + 1);
            v.push(a);
            v
        }).collect();
        let mut p_acc: Vec<Vec<f32>> = (0..n_users).map(|_| Vec::with_capacity(n_steps)).collect();
        let mut p_logits: Vec<Vec<f32>> = (0..n_users).map(|_| Vec::with_capacity(n_steps)).collect();
        let conf_bias = self.conf_bias;
        if in_graph_mk_multi {
            let mut polled_steps = 0usize;
            if self.rank == self.engram_host_rank && n_steps > 0 {
                if let Some(ref eh) = self.engram_host {
                    let ev = self.poll_event.0;
                    let rec_ok = !ev.is_null() && unsafe { rad_cuda::cudaEventRecord(ev, stream) } == rad_cuda::CUDA_SUCCESS;
                    if rec_ok {
                        let t1 = 1usize.min(n_steps - 1);
                        let t2 = 3usize.min(n_steps.saturating_sub(2));
                        let targets: &[usize] = if t2 > t1 { &[t1, t2] } else if n_steps >= 2 { &[t1] } else { &[] };
                        let mut stage = 0usize;
                        let mut polled = [[-1i32; 8]; 8];
                        let st_ptr = mtp.d_mk_state.ptr as *const RadMarkovMultiState;
                        let mut spin = 0u32;
                        while !targets.is_empty() {
                            let target_early = targets[stage];
                            let mut all_ready = true;
                            for u in 0..n_users {
                                for jj in polled_steps..=target_early {
                                    let tk = unsafe {
                                        let p = std::ptr::addr_of!((*st_ptr).out_tok[u][jj]);
                                        std::ptr::read_volatile(p)
                                    };
                                    if tk < 0 {
                                        all_ready = false;
                                        break;
                                    }
                                    polled[u][jj] = tk;
                                }
                                if !all_ready {
                                    break;
                                }
                            }
                            if all_ready {
                                let n_new = target_early + 1 - polled_steps;
                                let mut early_ctx = Vec::with_capacity(n_users * n_new);
                                for u in 0..n_users {
                                    let slen = init_sp_lens[u];
                                    for jj in polled_steps..=target_early {
                                        let idx = jj + 1;
                                        let mut c = [-1i32; 4];
                                        for back in 0..4usize {
                                            c[back] = if idx >= back {
                                                let pi = idx - back;
                                                if pi == 0 {
                                                    anchors[u]
                                                } else {
                                                    polled[u][pi - 1]
                                                }
                                            } else {
                                                let hb = back - idx;
                                                if slen > hb {
                                                    init_sp_ctxs[u][slen - 1 - hb]
                                                } else {
                                                    -1
                                                }
                                            };
                                        }
                                        early_ctx.push(c);
                                    }
                                }
                                eh.warm_table0_only_ctx(&early_ctx);
                                polled_steps = target_early + 1;
                                stage += 1;
                                if stage >= targets.len() {
                                    break;
                                }
                                continue;
                            }
                            spin = spin.wrapping_add(1);
                            if (spin & 63) == 0 {
                                let qrc = unsafe { crate::engine::cudaEventQuery(ev) };
                                if qrc != 600 {
                                    break;
                                }
                            }
                            std::hint::spin_loop();
                        }
                    }
                }
            }
            rad_cuda::sync_stream(stream).map_err(CudaFail)?;
            let otok = unsafe {
                let st = &*(mtp.d_mk_state.ptr as *const RadMarkovMultiState);
                st.out_tok
            };
            let cbase_slice = if has_conf { Some(mtp.d_conf_base.as_f32_slice()) } else { None };
            for j in 0..n_steps {
                for u in 0..n_users {
                    if let Some(cb) = cbase_slice {
                        let prev_tok = *outs[u].last().unwrap();
                        let cbase = cb[u * blk + j];
                        let cmk = mtp.conf_mk_bias.get(prev_tok as usize).copied().unwrap_or(0.0f32);
                        let z = cbase + cmk;
                        p_logits[u].push(z);
                        let su = hfd_slots_vec[u].max(0) as usize;
                        let (cb_u, p_ema_u, ema_obs) = self
                            .slot_spec
                            .get(su)
                            .map(|s| (s.conf_bias, s.ema_pos_acc[j.min(s.ema_pos_acc.len() - 1)], s.ema_pos_obs))
                            .unwrap_or((conf_bias, 0.72f32, 0));
                        let p_platt = (1.0f32 / (1.0f32 + (-(z + cb_u)).exp())).clamp(0.05f32, 0.99f32);
                        let p = if ema_obs >= 3 {
                            (0.75f32 * p_platt + 0.25f32 * p_ema_u).clamp(0.05f32, 0.99f32)
                        } else {
                            p_platt
                        };
                        p_acc[u].push(p);
                    }
                    outs[u].push(otok[u][j]);
                }
            }
            if self.rank == self.engram_host_rank && polled_steps == 0 && n_steps > 0 {
                if let Some(ref eh) = self.engram_host {
                    let mut d_ctx = Vec::with_capacity(n_users * (n_steps - polled_steps));
                    for u in 0..n_users {
                        let slen = init_sp_lens[u];
                        for j in polled_steps..n_steps {
                            let idx = j + 1;
                            let mut c = [-1i32; 4];
                            for back in 0..4usize {
                                c[back] = if idx >= back {
                                    outs[u][idx - back]
                                } else {
                                    let hb = back - idx;
                                    if slen > hb {
                                        init_sp_ctxs[u][slen - 1 - hb]
                                    } else {
                                        -1
                                    }
                                };
                            }
                            d_ctx.push(c);
                        }
                    }
                    eh.warm_table0_only_ctx(&d_ctx);
                }
            }
        } else {
        for j in 0..n_steps {
            if j > 0 {
                let prevs: Vec<i32> = outs.iter().map(|v| *v.last().unwrap()).collect();
                let pb = unsafe { std::slice::from_raw_parts(prevs.as_ptr() as *const u8, n_users * 4) };
                self.d_tok_ids.copy_from_offset(prev_off, pb, Some(stream)).map_err(CudaFail)?;
            }
            if !(j == 0 && use_ring_mtp) {
                let mut sp_pkt = vec![0u8; n_users * 8];
                if self.rank == 0 {
                    for u in 0..n_users {
                        let (st, sb) = if let Some(hist) = self.multi_histories.get(u) {
                            sam_soft_prior_lookup(hist, &outs[u])
                        } else {
                            (-1, 0.0f32)
                        };
                        sp_pkt[u * 8..u * 8 + 4].copy_from_slice(&st.to_le_bytes());
                        sp_pkt[u * 8 + 4..u * 8 + 8].copy_from_slice(&sb.to_bits().to_le_bytes());
                    }
                }
                comm.bcast_small_rdma(0, &mut sp_pkt)?;
                let mut sp_toks = Vec::with_capacity(n_users);
                let mut sp_bsts = Vec::with_capacity(n_users);
                for u in 0..n_users {
                    sp_toks.push(i32::from_le_bytes([sp_pkt[u * 8], sp_pkt[u * 8 + 1], sp_pkt[u * 8 + 2], sp_pkt[u * 8 + 3]]));
                    sp_bsts.push(f32::from_bits(u32::from_le_bytes([sp_pkt[u * 8 + 4], sp_pkt[u * 8 + 5], sp_pkt[u * 8 + 6], sp_pkt[u * 8 + 7]])));
                }
                let spt_b = unsafe { std::slice::from_raw_parts(sp_toks.as_ptr() as *const u8, n_users * 4) };
                let spb_b = unsafe { std::slice::from_raw_parts(sp_bsts.as_ptr() as *const u8, n_users * 4) };
                self.d_tok_ids.copy_from_offset(sptok_off, spt_b, Some(stream)).map_err(CudaFail)?;
                self.d_tok_ids.copy_from_offset(spbst_off, spb_b, Some(stream)).map_err(CudaFail)?;
            }
            unsafe {
                if use_shortlist {
                    cuda_ops::rad_cuda_markov_shortlist512_multi_hfd_sp_i8_f16(
                        mtp.d_sl_ids.ptr,
                        mtp.d_sl_scores.ptr,
                        mtp.markov_head_i8.ptr,
                        mtp.markov_head_scale.ptr,
                        mtp.markov_embed.ptr,
                        d_prev_ptr,
                        mtp.d_hfd_f.ptr,
                        mtp.d_hfd_b.ptr,
                        mtp.d_hfd_act.ptr,
                        d_hslot_ptr,
                        d_sptok_ptr,
                        d_spbst_ptr,
                        offset,
                        self.d_best_val.ptr,
                        self.d_best_id.ptr,
                        n_users as i32,
                        n_steps as i32,
                        j as i32,
                        v_local as i32,
                        m_rank,
                        stream,
                    );
                } else {
                    cuda_ops::rad_cuda_markov_argmax_multi_cs_hfd_sp_i8_f16(
                        self.d_logits.ptr,
                        mtp.markov_head_i8.ptr,
                        mtp.markov_head_scale.ptr,
                        mtp.markov_head_l2.ptr,
                        mtp.d_base_top2.ptr,
                        mtp.markov_embed.ptr,
                        d_prev_ptr,
                        mtp.d_hfd_f.ptr,
                        mtp.d_hfd_b.ptr,
                        mtp.d_hfd_act.ptr,
                        d_hslot_ptr,
                        d_sptok_ptr,
                        d_spbst_ptr,
                        offset,
                        self.d_arg_vals.ptr,
                        self.d_arg_ids.ptr,
                        self.d_best_val.ptr,
                        self.d_best_id.ptr,
                        n_users as i32,
                        n_steps as i32,
                        j as i32,
                        v_local as i32,
                        m_rank,
                        stream,
                    );
                }
            }
            rad_cuda::sync_stream(stream).map_err(CudaFail)?;
            let mut bvals = self.d_best_val.as_f32_slice()[..n_users].to_vec();
            let mut bids: Vec<i32> = unsafe { std::slice::from_raw_parts(self.d_best_id.ptr as *const i32, n_users) }.to_vec();
            for id in &mut bids {
                *id += offset;
            }
            comm.all_reduce_argmax(&mut bvals, &mut bids)?;
            let cbase_slice = if has_conf { Some(mtp.d_conf_base.as_f32_slice()) } else { None };
            for u in 0..n_users {
                if let Some(cb) = cbase_slice {
                    let prev_tok = *outs[u].last().unwrap();
                    let cbase = cb[u * blk + j];
                    let cmk = mtp.conf_mk_bias.get(prev_tok as usize).copied().unwrap_or(0.0f32);
                    let z = cbase + cmk;
                    p_logits[u].push(z);
                    let su = hfd_slots_vec[u].max(0) as usize;
                    let (cb_u, p_ema_u, ema_obs) = self
                        .slot_spec
                        .get(su)
                        .map(|s| (s.conf_bias, s.ema_pos_acc[j.min(s.ema_pos_acc.len() - 1)], s.ema_pos_obs))
                        .unwrap_or((conf_bias, 0.72f32, 0));
                    let p_platt = (1.0f32 / (1.0f32 + (-(z + cb_u)).exp())).clamp(0.05f32, 0.99f32);
                    let p = if ema_obs >= 3 {
                        (0.75f32 * p_platt + 0.25f32 * p_ema_u).clamp(0.05f32, 0.99f32)
                    } else {
                        p_platt
                    };
                    p_acc[u].push(p);
                }
                outs[u].push(bids[u]);
            }
        }
        if self.rank == self.engram_host_rank && n_steps > 0 {
            if let Some(ref eh) = self.engram_host {
                let mut d_ctx = Vec::with_capacity(n_users * n_steps);
                for u in 0..n_users {
                    let h = self.multi_histories.get(u).map(|v| v.as_slice()).unwrap_or(&[]);
                    let hl = h.len();
                    for j in 0..n_steps {
                        let idx = j + 1;
                        let mut c = [-1i32; 4];
                        for back in 0..4usize {
                            c[back] = if idx >= back {
                                outs[u][idx - back]
                            } else {
                                let hb = back - idx;
                                if hl >= hb { h[hl - hb] } else { -1 }
                            };
                        }
                        d_ctx.push(c);
                    }
                }
                eh.warm_table0_only_ctx(&d_ctx);
            }
        }
        }
        self.last_multi_p_acc = p_acc;
        self.last_multi_logits = p_logits;
        self.mtp = Some(mtp);
        Ok(outs)
    }

    pub fn plan_multi_knapsack(&mut self, drafts: &mut [Vec<i32>], q_dists: &mut [Vec<Vec<(i32, f32)>>], histories: &[&[i32]], slots: &[usize], has_ng: &[bool], rem_tokens: &[usize], k_cap: usize, draft_ms: f32) {
        let n_users = drafts.len();
        if n_users == 0 {
            return;
        }
        let no_knap = !tune_use_multi_knapsack();
        let mut p_all: Vec<Vec<f32>> = Vec::with_capacity(n_users);
        let mut orig_lens: Vec<usize> = Vec::with_capacity(n_users);
        let mut max_k = k_cap.max(2);
        for u in 0..n_users {
            orig_lens.push(if has_ng[u] { 0 } else { drafts[u].len() });
            let mut pu = if u < self.last_multi_p_acc.len() && !self.last_multi_p_acc[u].is_empty() && !has_ng[u] {
                self.last_multi_p_acc[u].clone()
            } else {
                let p_def = if has_ng[u] { 0.90f32 } else { 0.72f32 };
                vec![p_def; drafts[u].len().saturating_sub(1)]
            };
            if !has_ng[u] && drafts[u].len() >= 2 {
                let ext_lim = if n_users <= 4 {
                    24usize.saturating_sub(drafts[u].len()).min(14)
                } else {
                    16usize.saturating_sub(drafts[u].len()).min(10)
                };
                if ext_lim >= 2 {
                    let sl = slots.get(u).copied().unwrap_or(u);
                    let ext_res = self.extend_slot_sam(sl, histories[u], &drafts[u], ext_lim, 3);
                    if let Some((extra, diff_ver)) = ext_res {
                        let ps = if diff_ver { 0.94f32 } else { 0.80f32 };
                        for &tk in &extra {
                            drafts[u].push(tk);
                            pu.push(ps);
                        }
                    }
                }
            }
            if drafts[u].len() > max_k {
                max_k = drafts[u].len();
            }
            p_all.push(pu);
        }
        if no_knap {
            for u in 0..n_users {
                let cap_u = k_cap.min(rem_tokens.get(u).copied().unwrap_or(k_cap).max(1));
                drafts[u].truncate(cap_u);
                q_dists[u].truncate(drafts[u].len().saturating_sub(1));
            }
        } else {
            static C8_ROW_CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let c8_row_cap = *C8_ROW_CAP.get_or_init(|| {
                std::env::var("RAD_C8_ROW_CAP")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(48)
                    .clamp(16, 48)
            });
            let row_cap = if n_users == 1 {
                12usize
            } else if n_users >= 5 {
                c8_row_cap
            } else if n_users == 4 {
                48usize
            } else {
                40usize
            };
            let mut rem_adj = rem_tokens.to_vec();
            if n_users <= 3 && drafts.iter().map(|d| d.len()).sum::<usize>() >= 4 {
                let mut sum_rem: usize = rem_adj
                    .iter()
                    .enumerate()
                    .map(|(u, &r)| r.min(drafts[u].len()))
                    .sum();
                if sum_rem < 4 {
                    for u in 0..n_users {
                        rem_adj[u] = rem_adj[u].min(drafts[u].len());
                    }
                    while sum_rem < 4 {
                        let mut progressed = false;
                        for u in 0..n_users {
                            if sum_rem >= 4 {
                                break;
                            }
                            if rem_adj[u] < drafts[u].len() {
                                rem_adj[u] += 1;
                                sum_rem += 1;
                                progressed = true;
                            }
                        }
                        if !progressed {
                            break;
                        }
                    }
                }
            }
            let best_ks = knapsack_multi_alloc(&p_all, &rem_adj, max_k, row_cap, draft_ms.max(1.2f32), |m| self.est_ver_ms_batch(m, n_users));
            for u in 0..n_users {
                drafts[u].truncate(best_ks[u]);
                q_dists[u].truncate(drafts[u].len().saturating_sub(1));
            }
        }
        if self.rank == self.engram_host_rank {
            if let Some(ref eh) = self.engram_host {
                let mut w_ctx = Vec::new();
                for u in 0..n_users {
                    let start_j = orig_lens[u];
                    if start_j < drafts[u].len() {
                        let h = histories[u];
                        let hl = h.len();
                        for j in start_j..drafts[u].len() {
                            let mut c = [-1i32; 4];
                            for back in 0..4usize {
                                c[back] = if back <= j {
                                    drafts[u][j - back]
                                } else {
                                    let hb = back - j;
                                    if hl >= hb { h[hl - hb] } else { -1 }
                                };
                            }
                            w_ctx.push(c);
                        }
                    }
                }
                if !w_ctx.is_empty() {
                    eh.warm_table0_only_ctx(&w_ctx);
                }
            }
        }
    }

    pub fn step_multi_topk(
        &mut self,
        tokens: &[i32],
        slot_bases: &[i32],
        slot_pos: &[i32],
        slot_ctx: usize,
        comm: &mut Tp2Comm,
    ) -> Result<Vec<Vec<(f32, i32)>>> {
        let m = tokens.len();
        anyhow::ensure!(m > 0 && m <= MAX_DECODE_BATCH && slot_bases.len() == m && slot_pos.len() == m);
        let mi = m as i32;
        let stream: CudaStream = std::ptr::null_mut();
        let rdma_ptrs = comm.rdma_ptrs();
        static NO_MULTI_GRAPH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let no_graph = *NO_MULTI_GRAPH.get_or_init(|| std::env::var("RAD_NO_MULTI_GRAPH").map(|v| v == "1").unwrap_or(false));
        let use_graph = !no_graph && rdma_ptrs.is_some();
        self.forward_multi_layers(tokens, slot_bases, slot_pos, slot_ctx, use_graph, comm)?;

        let has_mtp = self.mtp.is_some();
        if use_graph {
            let hkey = (m, slot_ctx);
            if !self.head_multi_topk_graphs.contains_key(&hkey) {
                let g = unsafe {
                    CudaCapturedGraph::capture(|gs| {
                        if has_mtp {
                            self.aux_stream.fork(gs);
                            if let Some(ref mtp) = self.mtp {
                                self.enqueue_update_mtp_multi_aux(mtp, mi, slot_ctx as i32, self.aux_stream.stream);
                            }
                        }
                        self.head_proj(self.d_normed.ptr, self.d_logits.ptr, mi, gs);
                        cuda_ops::rad_cuda_topk32_f16(
                            self.d_logits.ptr,
                            self.d_topk_vals.ptr,
                            self.d_topk_ids_out.ptr,
                            mi,
                            self.head.n as i32,
                            gs,
                        );
                        if has_mtp {
                            self.aux_stream.join(gs);
                        }
                    })
                }
                .map_err(CudaFail)?;
                self.head_multi_topk_graphs.insert(hkey, g);
            }
            self.head_multi_topk_graphs.get(&hkey).unwrap().launch_on(stream).map_err(CudaFail)?;
        } else {
            unsafe {
                if has_mtp {
                    self.aux_stream.fork(stream);
                    if let Some(ref mtp) = self.mtp {
                        self.enqueue_update_mtp_multi_aux(mtp, mi, slot_ctx as i32, self.aux_stream.stream);
                    }
                }
                self.head_proj(self.d_normed.ptr, self.d_logits.ptr, mi, stream);
                cuda_ops::rad_cuda_topk32_f16(
                    self.d_logits.ptr,
                    self.d_topk_vals.ptr,
                    self.d_topk_ids_out.ptr,
                    mi,
                    self.head.n as i32,
                    stream,
                );
                if has_mtp {
                    self.aux_stream.join(stream);
                }
            }
        }
        rad_cuda::sync_device().map_err(CudaFail)?;
        let n_tot = m * 32;
        let local_vals = self.d_topk_vals.as_f32_slice()[..n_tot].to_vec();
        let mut local_ids: Vec<i32> = unsafe { std::slice::from_raw_parts(self.d_topk_ids_out.ptr as *const i32, n_tot) }.to_vec();
        let offset = (self.rank * self.head.n) as i32;
        for id in &mut local_ids {
            *id += offset;
        }
        let (all_v, all_i) = comm.all_gather_topk(&local_vals, &local_ids)?;
        let world = comm.world_size();
        let mut rows = Vec::with_capacity(m);
        for r in 0..m {
            let mut row = Vec::with_capacity(32 * world);
            for k in 0..32 {
                let idx = r * 32 + k;
                row.push((all_v[idx], all_i[idx]));
            }
            if world > 1 {
                for k in 0..32 {
                    let idx = n_tot + r * 32 + k;
                    row.push((all_v[idx], all_i[idx]));
                }
            }
            row.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            rows.push(row);
        }
        Ok(rows)
    }

    pub fn step_multi_topk_synced(
        &mut self,
        tokens: &[i32],
        slot_bases: &[i32],
        slot_pos: &[i32],
        slot_ctx: usize,
        comm: &mut Tp2Comm,
    ) -> Result<Vec<Vec<(f32, i32)>>> {
        let m = tokens.len();
        let mut flat = Vec::with_capacity(1 + 3 * m);
        flat.push(slot_ctx as i32);
        flat.extend_from_slice(tokens);
        flat.extend_from_slice(slot_bases);
        flat.extend_from_slice(slot_pos);
        comm.broadcast_cmd_i32_vec(15u32, &flat)?;
        self.step_multi_topk(tokens, slot_bases, slot_pos, slot_ctx, comm)
    }

    pub fn step_multi_synced(
        &mut self,
        tokens: &[i32],
        slot_bases: &[i32],
        slot_pos: &[i32],
        slot_ctx: usize,
        comm: &mut Tp2Comm,
    ) -> Result<Vec<i32>> {
        let m = tokens.len();
        let mut flat = Vec::with_capacity(1 + 3 * m);
        flat.push(slot_ctx as i32);
        flat.extend_from_slice(tokens);
        flat.extend_from_slice(slot_bases);
        flat.extend_from_slice(slot_pos);
        comm.broadcast_cmd_i32_vec(10u32, &flat)?;
        self.step_multi(tokens, slot_bases, slot_pos, slot_ctx, comm)
    }

    pub fn prefill_multi_synced(
        &mut self,
        tokens: &[i32],
        slot_bases: &[i32],
        slot_pos: &[i32],
        last_indices: &[i32],
        slot_ctx: usize,
        comm: &mut Tp2Comm,
    ) -> Result<Vec<i32>> {
        let m = tokens.len();
        let n_out = last_indices.len();
        let mut flat = Vec::with_capacity(3 + 3 * m + n_out);
        flat.push(slot_ctx as i32);
        flat.push(m as i32);
        flat.push(n_out as i32);
        flat.extend_from_slice(tokens);
        flat.extend_from_slice(slot_bases);
        flat.extend_from_slice(slot_pos);
        flat.extend_from_slice(last_indices);
        comm.broadcast_cmd_i32_vec(11u32, &flat)?;
        self.prefill_multi(tokens, slot_bases, slot_pos, last_indices, slot_ctx, comm)
    }

    pub fn draft_dspark_multi_synced(
        &mut self,
        anchors: &[i32],
        slot_bases: &[i32],
        slot_pos: &[i32],
        slot_ctx: usize,
        n_draft: usize,
        is_b2: bool,
        comm: &mut Tp2Comm,
    ) -> Result<Vec<Vec<i32>>> {
        let n_users = anchors.len();
        let n_draft_wire = (n_draft & 0xffff) | if is_b2 { 1usize << 16 } else { 0 };
        let mut flat = Vec::with_capacity(2 + 3 * n_users);
        flat.push(slot_ctx as i32);
        flat.push(n_draft_wire as i32);
        flat.extend_from_slice(anchors);
        flat.extend_from_slice(slot_bases);
        flat.extend_from_slice(slot_pos);
        comm.broadcast_cmd_i32_vec(12u32, &flat)?;
        self.draft_dspark_multi(anchors, slot_bases, slot_pos, slot_ctx, n_draft_wire, comm)
    }

    pub fn draft_dspark_multi_sampled(
        &mut self,
        anchors: &[i32],
        slot_bases: &[i32],
        slot_pos: &[i32],
        user_params: &[SamplingParams],
        user_seeds: &[u64],
        slot_ctx: usize,
        n_draft: usize,
        comm: &mut Tp2Comm,
    ) -> Result<(Vec<Vec<i32>>, Vec<Vec<Vec<(i32, f32)>>>)> {
        let n_users = anchors.len();
        let Some(mtp) = self.mtp.take() else {
            return Ok((anchors.iter().map(|&a| vec![a]).collect(), vec![Vec::new(); n_users]));
        };
        let tc = self.cfg.text_config.clone();
        let d = tc.hidden_size;
        let blk_full = tc.dspark_block_size.max(2).min(8);
        let blk = if multi_c8_blk4() && n_users * blk_full > 32 {
            (32 / n_users.max(1)).max(2).min(blk_full)
        } else if n_users * blk_full > 48 {
            (48 / n_users.max(1)).max(1).min(blk_full)
        } else {
            blk_full
        };
        let n_steps = n_draft.clamp(1, blk);
        let m_tot = n_users * blk;
        let mi = m_tot as i32;
        let n_heads_local = tc.num_attention_heads / self.world;
        let stream: CudaStream = std::ptr::null_mut();
        let attn_scale = 1.0f32 / (tc.head_dim as f32).sqrt();
        let rdma_ptrs = comm.rdma_ptrs();
        let (branch_dst0, branch_dst1) = (
            rdma_ptrs.map(|(s, _)| s).unwrap_or(self.d_branch_out.ptr),
            comm.rdma_ptrs_slot(1).map(|(s, _)| s).unwrap_or(self.d_branch_out.ptr),
        );
        static NO_MULTI_GRAPH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let no_graph = *NO_MULTI_GRAPH.get_or_init(|| std::env::var("RAD_NO_MULTI_GRAPH").map(|v| v == "1").unwrap_or(false));
        let use_graph = !no_graph && rdma_ptrs.is_some();
        let v_local = self.head.n;
        let m_rank = tc.dspark_markov_rank.max(1) as i32;
        let offset = (self.rank * v_local) as i32;
        let world = comm.world_size();

        let qnorm_on = dspark_qnorm_enabled();
        let pos_shift = dspark_pos_shift();
        let mut draft_in = vec![tc.dspark_noise_token_id; m_tot];
        let mut mr_pos = vec![0i32; m_tot];
        for u in 0..n_users {
            draft_in[u * blk] = anchors[u];
            let rp = (slot_pos[u] + pos_shift).max(0);
            for j in 0..blk {
                mr_pos[u * blk + j] = rp + j as i32;
            }
        }
        let tok_bytes = unsafe { std::slice::from_raw_parts(draft_in.as_ptr() as *const u8, m_tot * 4) };
        let base_bytes = unsafe { std::slice::from_raw_parts(slot_bases.as_ptr() as *const u8, n_users * 4) };
        let pos_bytes = unsafe { std::slice::from_raw_parts(mr_pos.as_ptr() as *const u8, m_tot * 4) };
        let pos0_bytes = unsafe { std::slice::from_raw_parts(slot_pos.as_ptr() as *const u8, n_users * 4) };
        self.d_tok_ids.copy_from(tok_bytes, Some(stream)).map_err(CudaFail)?;
        self.d_multi_bases.copy_from(base_bytes, Some(stream)).map_err(CudaFail)?;
        self.d_multi_pos.copy_from(pos_bytes, Some(stream)).map_err(CudaFail)?;
        self.d_gather_idx.copy_from(pos0_bytes, Some(stream)).map_err(CudaFail)?;

        let d_bases = self.d_multi_bases.ptr as *const i32;
        let d_pos = self.d_multi_pos.ptr as *const i32;
        let d_pos0 = self.d_gather_idx.ptr as *const i32;

        unsafe {
            self.embed_to_mhc(self.d_tok_ids.ptr as *const i32, self.d_streams.ptr, mi, stream);
        }

        let u_blk_key = (n_users << 4) | blk;
        for l in 0..mtp.layers.len() {
            if use_graph {
                let gkey = (l, u_blk_key, slot_ctx);
                if !self.mtp_multi_attn_graphs.contains_key(&gkey) {
                    let (rs, rr) = comm.rdma_ptrs_slot(1).unwrap();
                    let g = unsafe {
                        CudaCapturedGraph::capture(|gs| {
                            let lw = &mtp.layers[l];
                            let aux = self.aux_stream.stream;
                            if l > 0 {
                                cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(self.d_streams.ptr, rs, rr, self.d_h_coeff.ptr as *const f32, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.hc_eps, gs);
                            }
                            let prev_pre = if l == 0 { std::ptr::null() } else { self.d_pre_b.ptr as *const c_void };
                            cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_attn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8), lw.hc_attn_fn_sc.ptr, lw.hc_attn_base.ptr, lw.hc_attn_scale.ptr, prev_pre, lw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, self.d_normed.ptr, mi, d as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                            let dual_ok = self.qkv_a_dual_proj(self.d_normed.ptr, lw, self.d_q_lora.ptr, self.d_kv.ptr, mi, gs);
                            self.aux_stream.fork(gs);
                            if !dual_ok {
                                self.exl3_proj_aux(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, mi, 0, aux);
                            }
                            cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, mi, tc.head_dim as i32, tc.rms_norm_eps, aux);
                            if !dual_ok {
                                self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, mi, 0, gs);
                            }
                            self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.ptr_q(), mi, gs);
                            if qnorm_on {
                                cuda_ops::rad_cuda_rms_norm_unit_f16(self.ptr_q(), mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, gs);
                            }
                            self.aux_stream.join(gs);
                            cuda_ops::rad_cuda_rope_yarn_multi_f16(self.ptr_q(), self.d_kv_normed.ptr, mi, n_heads_local as i32, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, d_pos, tc.rope_theta, 0, 1.0f32, gs);
                            let sink_ptr = (lw.attn_sink.ptr as *const f32).add(self.rank * n_heads_local);
                            cuda_ops::rad_cuda_mqa_attn_sink_dspark_multi_f16(
                                self.ptr_q(),
                                mtp.kv_caches[l].k_cache.ptr,
                                self.d_kv_normed.ptr,
                                sink_ptr,
                                self.ptr_attn_out(),
                                n_users as i32,
                                blk as i32,
                                n_heads_local as i32,
                                d_bases,
                                d_pos0,
                                slot_ctx as i32,
                                SW_DEC_SLOT_RING as i32,
                                tc.sliding_window as i32,
                                attn_scale,
                                tc.qk_rope_head_dim as i32,
                                tc.rope_theta,
                                pos_shift,
                                gs,
                            );
                            self.wo_ab_proj(lw, branch_dst0, mi, gs);
                        })
                    }
                    .map_err(CudaFail)?;
                    self.mtp_multi_attn_graphs.insert(gkey, g);
                }
                self.mtp_multi_attn_graphs.get(&gkey).unwrap().launch_on(stream).map_err(CudaFail)?;
            } else {
                unsafe {
                    let lw = &mtp.layers[l];
                    let prev_pre = if l == 0 { std::ptr::null() } else { self.d_pre_b.ptr as *const c_void };
                    cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_attn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8), lw.hc_attn_fn_sc.ptr, lw.hc_attn_base.ptr, lw.hc_attn_scale.ptr, prev_pre, lw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, self.d_normed.ptr, mi, d as i32, tc.rms_norm_eps, tc.hc_eps, stream);
                    self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, mi, 0, stream);
                    cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_q_lora.ptr, lw.q_norm.ptr, self.d_q_normed.ptr, mi, tc.q_lora_rank as i32, tc.rms_norm_eps, stream);
                    self.exl3_proj(self.d_q_normed.ptr, &lw.wq_b, self.ptr_q(), mi, 0, stream);
                    if qnorm_on {
                        cuda_ops::rad_cuda_rms_norm_unit_f16(self.ptr_q(), mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, stream);
                    }
                    self.exl3_proj(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, mi, 0, stream);
                    cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, mi, tc.head_dim as i32, tc.rms_norm_eps, stream);
                    cuda_ops::rad_cuda_rope_yarn_multi_f16(self.ptr_q(), self.d_kv_normed.ptr, mi, n_heads_local as i32, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, d_pos, tc.rope_theta, 0, 1.0f32, stream);
                    let sink_ptr = (lw.attn_sink.ptr as *const f32).add(self.rank * n_heads_local);
                    cuda_ops::rad_cuda_mqa_attn_sink_dspark_multi_f16(
                        self.ptr_q(),
                        mtp.kv_caches[l].k_cache.ptr,
                        self.d_kv_normed.ptr,
                        sink_ptr,
                        self.ptr_attn_out(),
                        n_users as i32,
                        blk as i32,
                        n_heads_local as i32,
                        d_bases,
                        d_pos0,
                        slot_ctx as i32,
                        SW_DEC_SLOT_RING as i32,
                        tc.sliding_window as i32,
                        attn_scale,
                        tc.qk_rope_head_dim as i32,
                        tc.rope_theta,
                        pos_shift,
                        stream,
                    );
                    self.wo_ab_proj(lw, branch_dst0, mi, stream);
                }
            }
            let pf0 = Some((mtp.layers[l].shared_w1.trellis.ptr as *const c_void, mtp.layers[l].shared_w1.trellis.len));
            let (b_self, b_peer) = self.exchange_branch_slot_pf(m_tot, 0, pf0, comm)?;
            if use_graph {
                let fkey = (l, u_blk_key);
                if !self.mtp_multi_ffn_graphs.contains_key(&fkey) {
                    let g = unsafe {
                        CudaCapturedGraph::capture(|gs| {
                            let lw = &mtp.layers[l];
                            let aux = self.aux_stream.stream;
                            cuda_ops::rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(self.d_streams.ptr, b_self, b_peer, lw.hc_ffn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_ffn_fn_i8), lw.hc_ffn_fn_sc.ptr, lw.hc_ffn_base.ptr, lw.hc_ffn_scale.ptr, self.d_pre_a.ptr, lw.ffn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_b.ptr, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                            let tk = tc.dspark_num_experts_per_tok as i32;
                            self.aux_stream.fork(gs);
                            self.shared_gu_swiglu_proj(self.d_normed.ptr, lw, self.d_shared_g.ptr, mi, tc.swiglu_limit, true, aux);
                            self.exl3_proj_prerot_aux(self.d_shared_g.ptr, &lw.shared_w2, self.d_shared_out.ptr, mi, 0, aux);
                            self.moe_route_layer(lw, mi, tc.dspark_n_routed_experts as i32, tk, tc.routed_scaling_factor, self.mtp_expert_top_p(), 0, gs);
                            self.moe_experts_and_combine(lw, tk, mi, true, branch_dst1, gs);
                        })
                    }
                    .map_err(CudaFail)?;
                    self.mtp_multi_ffn_graphs.insert(fkey, g);
                }
                self.mtp_multi_ffn_graphs.get(&fkey).unwrap().launch_on(stream).map_err(CudaFail)?;
            } else {
                unsafe {
                    let lw = &mtp.layers[l];
                    cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(self.d_streams.ptr, b_self, b_peer, self.d_h_coeff.ptr as *const f32, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.hc_eps, stream);
                    cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_ffn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_ffn_fn_i8), lw.hc_ffn_fn_sc.ptr, lw.hc_ffn_base.ptr, lw.hc_ffn_scale.ptr, self.d_pre_a.ptr, lw.ffn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_b.ptr, self.d_normed.ptr, mi, d as i32, tc.rms_norm_eps, tc.hc_eps, stream);
                    let tk = tc.dspark_num_experts_per_tok as i32;
                    cuda_ops::rad_cuda_moe_route_sqrtsoftplus(self.d_normed.ptr, lw.gate_w.ptr, lw.gate_bias.ptr, self.d_gate_raw.ptr, self.d_gate_sel.ptr, self.d_topk_ids.ptr, self.d_topk_weights.ptr, mi, tc.dspark_n_routed_experts as i32, d as i32, tk, tc.routed_scaling_factor, stream);
                    self.exl3_proj(self.d_normed.ptr, &lw.shared_w1, self.d_shared_g.ptr, mi, 0, stream);
                    self.exl3_proj_swiglu(self.d_normed.ptr, &lw.shared_w3, self.d_shared_g.ptr, lw.shared_w2.suh_or_null(), self.d_shared_g.ptr, mi, tc.swiglu_limit, stream);
                    self.exl3_proj_prerot(self.d_shared_g.ptr, &lw.shared_w2, self.d_shared_out.ptr, mi, 0, stream);
                    self.moe_experts_and_combine(lw, tk, mi, false, branch_dst1, stream);
                }
            }
            let pf1 = if l + 1 < mtp.layers.len() {
                Some((mtp.layers[l + 1].wq_a.trellis.ptr as *const c_void, mtp.layers[l + 1].wq_a.trellis.len))
            } else {
                None
            };
            let (b_self2, b_peer2) = self.exchange_branch_slot_pf(m_tot, 1, pf1, comm)?;
            if !use_graph {
                unsafe {
                    if l + 1 == mtp.layers.len() {
                        cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(self.d_streams.ptr, b_self2, b_peer2, self.d_h_coeff.ptr as *const f32, self.d_pre_b.ptr, mtp.final_norm.ptr, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, stream);
                    } else {
                        cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(self.d_streams.ptr, b_self2, b_peer2, self.d_h_coeff.ptr as *const f32, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.hc_eps, stream);
                    }
                }
            }
        }

        let n_head = n_users * n_steps;
        if n_steps < blk {
            let mut head_idx = Vec::with_capacity(n_head);
            for u in 0..n_users {
                for j in 0..n_steps {
                    head_idx.push((u * blk + j) as i32);
                }
            }
            let hbytes = unsafe { std::slice::from_raw_parts(head_idx.as_ptr() as *const u8, n_head * 4) };
            self.d_gather_idx.copy_from(hbytes, Some(stream)).map_err(CudaFail)?;
        }
        let has_conf = mtp.conf_head.is_some() && m_tot <= 64;
        unsafe {
            if use_graph {
                let (rs, rr) = comm.rdma_ptrs_slot(1).unwrap();
                cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(self.d_streams.ptr, rs, rr, self.d_h_coeff.ptr as *const f32, self.d_pre_b.ptr, mtp.final_norm.ptr, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, stream);
            }
            if has_conf {
                if let Some(ref cw) = mtp.conf_head {
                    self.enqueue_dspark_conf_base(self.d_streams.ptr, self.d_pre_b.ptr, self.d_normed.ptr, cw.ptr, mtp.d_conf_base.ptr, mi, d as i32, stream);
                }
            }
            if n_steps < blk {
                cuda_ops::rad_cuda_gather_rows_f16(self.d_normed.ptr, self.d_branch_out.ptr, self.d_gather_idx.ptr as *const i32, n_head as i32, d as i32, stream);
                self.draft_head_proj(self.d_branch_out.ptr, self.d_logits.ptr, n_head as i32, stream);
            } else {
                self.draft_head_proj(self.d_normed.ptr, self.d_logits.ptr, mi, stream);
            }
        }

        let mut outs: Vec<Vec<i32>> = anchors.iter().map(|&a| {
            let mut v = Vec::with_capacity(n_steps + 1);
            v.push(a);
            v
        }).collect();
        let mut q_dists: Vec<Vec<Vec<(i32, f32)>>> = (0..n_users).map(|_| Vec::with_capacity(n_steps)).collect();
        let mut p_acc: Vec<Vec<f32>> = (0..n_users).map(|_| Vec::with_capacity(n_steps)).collect();
        let mut p_logits: Vec<Vec<f32>> = (0..n_users).map(|_| Vec::with_capacity(n_steps)).collect();
        let conf_bias = self.conf_bias;
        let n_tot = n_users * 32;
        for j in 0..n_steps {
            for u in 0..n_users {
                let prev_tok = *outs[u].last().unwrap();
                unsafe {
                    let row_ptr = (self.d_logits.ptr as *const u8).add((u * n_steps + j) * v_local * 2) as *const c_void;
                    let bv_ptr = (self.d_arg_vals.ptr as *mut u8).add(u * 2048 * 4) as *mut c_void;
                    let bi_ptr = (self.d_arg_ids.ptr as *mut u8).add(u * 2048 * 4) as *mut c_void;
                    let ov_ptr = (self.d_topk_vals.ptr as *mut u8).add(u * 32 * 4) as *mut c_void;
                    let oi_ptr = (self.d_topk_ids_out.ptr as *mut u8).add(u * 32 * 4) as *mut c_void;
                    cuda_ops::rad_cuda_markov_topk32_i8_f16(
                        row_ptr,
                        mtp.markov_head_i8.ptr,
                        mtp.markov_head_scale.ptr,
                        mtp.markov_embed.ptr,
                        prev_tok,
                        bv_ptr,
                        bi_ptr,
                        ov_ptr,
                        oi_ptr,
                        v_local as i32,
                        m_rank,
                        stream,
                    );
                }
            }
            rad_cuda::sync_stream(stream).map_err(CudaFail)?;
            let local_vals = self.d_topk_vals.as_f32_slice()[..n_tot].to_vec();
            let mut local_ids: Vec<i32> = unsafe { std::slice::from_raw_parts(self.d_topk_ids_out.ptr as *const i32, n_tot) }.to_vec();
            for id in &mut local_ids {
                *id += offset;
            }
            let (all_v, all_i) = comm.all_gather_topk(&local_vals, &local_ids)?;
            let cbase_slice = if has_conf { Some(mtp.d_conf_base.as_f32_slice()) } else { None };
            for u in 0..n_users {
                let mut row: Vec<(f32, i32)> = Vec::with_capacity(32 * world);
                for k in 0..32 {
                    let idx = u * 32 + k;
                    row.push((all_v[idx], all_i[idx]));
                }
                if world > 1 {
                    for k in 0..32 {
                        let idx = n_tot + u * 32 + k;
                        row.push((all_v[idx], all_i[idx]));
                    }
                }
                row.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let q_dist = build_sampling_dist(&row, &[], None, &user_params[u]);
                let draft_seed = user_seeds[u].wrapping_add((slot_pos[u] as usize + j) as u64);
                let bid = sample_from_dist(&q_dist, draft_seed);
                if let Some(cb) = cbase_slice {
                    let prev_tok = *outs[u].last().unwrap();
                    let cbase = cb[u * blk + j];
                    let cmk = mtp.conf_mk_bias.get(prev_tok as usize).copied().unwrap_or(0.0f32);
                    let z = cbase + cmk;
                    p_logits[u].push(z);
                    let su = ((slot_bases[u] as usize) / slot_ctx.max(1)).min(MAX_KV_SLOTS - 1);
                    let cb_u = self.slot_spec.get(su).map(|s| s.conf_bias).unwrap_or(conf_bias);
                    let p = (1.0f32 / (1.0f32 + (-(z + cb_u)).exp())).clamp(0.05f32, 0.99f32);
                    p_acc[u].push(p);
                }
                outs[u].push(bid);
                q_dists[u].push(q_dist);
            }
        }
        self.last_multi_p_acc = p_acc;
        self.last_multi_logits = p_logits;
        self.mtp = Some(mtp);
        Ok((outs, q_dists))
    }

    pub fn draft_dspark_multi_sampled_synced(
        &mut self,
        anchors: &[i32],
        slot_bases: &[i32],
        slot_pos: &[i32],
        user_params: &[SamplingParams],
        user_seeds: &[u64],
        slot_ctx: usize,
        n_draft: usize,
        comm: &mut Tp2Comm,
    ) -> Result<(Vec<Vec<i32>>, Vec<Vec<Vec<(i32, f32)>>>)> {
        let n_users = anchors.len();
        let mut flat = Vec::with_capacity(3 + 8 * n_users);
        flat.push(slot_ctx as i32);
        flat.push(n_draft as i32);
        flat.push(n_users as i32);
        flat.extend_from_slice(anchors);
        flat.extend_from_slice(slot_bases);
        flat.extend_from_slice(slot_pos);
        for u in 0..n_users {
            flat.push(user_params[u].temperature.to_bits() as i32);
            flat.push(user_params[u].top_p.to_bits() as i32);
            flat.push(user_params[u].top_k as i32);
            flat.push((user_seeds[u] & 0xffff_ffff) as i32);
            flat.push((user_seeds[u] >> 32) as i32);
        }
        comm.broadcast_cmd_i32_vec(17u32, &flat)?;
        self.draft_dspark_multi_sampled(anchors, slot_bases, slot_pos, user_params, user_seeds, slot_ctx, n_draft, comm)
    }
}

#[cfg(test)]
mod multi_knapsack_tests {
    use super::*;

    #[test]
    fn knapsack_snaps_to_prewarmed_and_matches_weighted_objective() {
        let ver = |m: usize| -> f32 {
            let mf = m as f32;
            let u = 240.0f32 * (1.0f32 - (234.0f32 / 240.0f32).powf(mf));
            22.0f32 + 0.40f32 * u + 0.30f32 * mf
        };
        let prewarmed = [4usize, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 36, 40, 44, 48];
        let p4 = vec![
            vec![0.85f32; 8],
            vec![0.85f32; 8],
            vec![0.80f32; 8],
            vec![0.75f32; 8],
        ];
        let ks4 = knapsack_multi_alloc(&p4, &[200, 100, 100, 100], 9, 48, 3.5f32, ver);
        let tot4: usize = ks4.iter().sum();
        assert!(prewarmed.contains(&tot4), "tot4={tot4} not prewarmed");
        assert!(ks4[0] >= ks4[3]);

        let p1 = vec![vec![0.90f32; 11]];
        let ks1 = knapsack_multi_alloc(&p1, &[40], 12, 12, 3.0f32, ver);
        assert!(matches!(ks1[0], 4 | 6 | 8 | 10 | 12), "ks1={ks1:?}");

        let p4_unif = vec![vec![0.82f32; 8]; 4];
        let ks4_u = knapsack_multi_alloc(&p4_unif, &[102, 100, 101, 104], 9, 40, 3.5f32, ver);
        let tot4_u: usize = ks4_u.iter().sum();
        assert!(prewarmed.contains(&tot4_u), "tot4_u={tot4_u} not prewarmed");
        let max_ku = *ks4_u.iter().max().unwrap();
        let min_ku = *ks4_u.iter().min().unwrap();
        assert!(max_ku - min_ku <= 1, "uniform rem should balance ks4_u={ks4_u:?}");

        let ks4_lag = knapsack_multi_alloc(&p4_unif, &[105, 100, 110, 120], 9, 40, 3.5f32, ver);
        let tot4_l: usize = ks4_lag.iter().sum();
        assert!(prewarmed.contains(&tot4_l), "tot4_l={tot4_l} not prewarmed");
        assert!(ks4_lag[3] >= ks4_lag[1], "straggler should get >= leader ks4_lag={ks4_lag:?}");

        let p8 = vec![vec![0.82f32; 5]; 8];
        let ks8 = knapsack_multi_alloc(&p8, &[100; 8], 6, 48, 4.0f32, ver);
        let tot8: usize = ks8.iter().sum();
        assert!(prewarmed.contains(&tot8) && (tot8 & 3) == 0, "tot8={tot8} not prewarmed");
        assert!(tot8 >= 32 && tot8 <= 48, "tot8={tot8}");
    }
}
