use anyhow::Result;
use core::ffi::c_void;
use rad_cuda::comm::Tp2Comm;
use rad_cuda::{CudaCapturedGraph, CudaFail, CudaStream};
use crate::cuda_ops;
use crate::engine::{Dsv41Engine, MAX_BATCH, MAX_DECODE_BATCH, MAX_KV_SLOTS, SW_SLOT_RING};
use crate::mtp::DsparkMtp;

impl Dsv41Engine {
    pub fn set_kv_slot(&mut self, base: usize, ctx: usize) {
        self.kv_slot_base = base;
        self.kv_slot_ctx = ctx.min(self.max_ctx.saturating_sub(base)).max(1);
        self.kv_raw_base = (base / self.kv_slot_ctx).min(MAX_KV_SLOTS - 1) * SW_SLOT_RING;
    }

    pub fn set_kv_slot_synced(&mut self, base: usize, ctx: usize, comm: &mut Tp2Comm) -> Result<()> {
        comm.broadcast_cmd_u32s(9u32, &[base as u32, ctx as u32])?;
        self.set_kv_slot(base, ctx);
        Ok(())
    }

    pub fn set_pos_synced(&mut self, pos: usize, ctx_row: usize, comm: &mut Tp2Comm) -> Result<()> {
        comm.broadcast_cmd_u32s(3u32, &[pos as u32, ctx_row as u32])?;
        self.pos = pos;
        if let Some(ref mut mtp) = self.mtp {
            mtp.last_ctx_row = ctx_row;
        }
        Ok(())
    }

    unsafe fn enqueue_attn_half_multi(
        &self,
        l: usize,
        m: usize,
        slot_ctx: usize,
        prev_mix: Option<(*const c_void, *const c_void)>,
        branch_dst: *mut c_void,
        stream: CudaStream,
    ) {
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size;
        let mi = m as i32;
        let n_heads_local = tc.num_attention_heads / self.world;
        let attn_scale = 1.0f32 / (tc.head_dim as f32).sqrt();
        let d_bases = self.d_multi_bases.ptr as *const i32;
        let d_pos = self.d_multi_pos.ptr as *const i32;
        if let Some((b_self_p, b_peer_p)) = prev_mix {
            cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(
                self.d_streams.ptr,
                b_self_p,
                b_peer_p,
                self.d_h_coeff.ptr as *const f32,
                self.d_pre_b.ptr,
                self.layers[l].attn_norm.ptr,
                self.d_normed.ptr,
                mi,
                d as i32,
                tc.hc_sinkhorn_iters as i32,
                tc.rms_norm_eps,
                tc.hc_eps,
                stream,
            );
        }
        let lw = &self.layers[l];
        let is_comp = tc.compress_ratios.get(l).copied().unwrap_or(0) > 0;
        let (r_theta, r_orig) = if is_comp {
            (tc.compress_rope_theta, tc.rope_scaling.original_max_position_embeddings as i32)
        } else {
            (tc.rope_theta, 0)
        };
        let aux = self.aux_stream.stream;
        if l > 0 && self.engram_layers.is_empty() {
            self.aux_stream.fork(stream);
            if let Some(ref mtp) = self.mtp {
                if let Some(slot) = tc.dspark_target_layer_ids.iter().position(|&id| id == l) {
                    cuda_ops::rad_cuda_mhc_collapse_mean_to_f16(
                        self.d_streams.ptr,
                        mtp.d_taps_f16.ptr,
                        mi,
                        d as i32,
                        (3 * d) as i32,
                        (slot * d) as i32,
                        aux,
                    );
                }
            }
            cuda_ops::rad_cuda_mhc_coeff_proj_only(
                self.d_streams.ptr,
                lw.hc_attn_fn.ptr,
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
            self.exl3_proj_aux(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, mi, 0, aux);
            cuda_ops::rad_cuda_kv_norm_rope_scatter_multi_f16(
                self.d_kv.ptr,
                lw.kv_norm.ptr,
                self.kv_caches[l].k_cache.ptr,
                mi,
                d_bases,
                d_pos,
                slot_ctx as i32,
                SW_SLOT_RING as i32,
                tc.head_dim as i32,
                tc.qk_rope_head_dim as i32,
                r_theta,
                r_orig,
                tc.rms_norm_eps,
                aux,
            );
            self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, mi, 0, stream);
            cuda_ops::rad_cuda_rms_norm_bf16w_wht128_f16(
                self.d_q_lora.ptr,
                lw.q_norm.ptr,
                lw.wq_b.suh.ptr,
                self.d_xrot.ptr,
                mi,
                tc.q_lora_rank as i32,
                tc.rms_norm_eps,
                self.wht_scale,
                stream,
            );
            self.exl3_proj_prerot(self.d_xrot.ptr, &lw.wq_b, self.d_q.ptr, mi, 0, stream);
            cuda_ops::rad_cuda_rope_yarn_multi_f16(
                self.d_q.ptr,
                std::ptr::null_mut(),
                mi,
                n_heads_local as i32,
                0,
                tc.head_dim as i32,
                tc.qk_rope_head_dim as i32,
                d_pos,
                r_theta,
                r_orig,
                1.0f32,
                stream,
            );
            self.aux_stream.join(stream);
        } else {
            if let Some(ref mtp) = self.mtp {
                if let Some(slot) = tc.dspark_target_layer_ids.iter().position(|&id| id == l) {
                    cuda_ops::rad_cuda_mhc_collapse_mean_to_f16(
                        self.d_streams.ptr,
                        mtp.d_taps_f16.ptr,
                        mi,
                        d as i32,
                        (3 * d) as i32,
                        (slot * d) as i32,
                        stream,
                    );
                }
            }
            let prev_pre = if l == 0 { std::ptr::null() } else { self.d_pre_b.ptr as *const c_void };
            cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(
                self.d_streams.ptr,
                lw.hc_attn_fn.ptr,
                lw.hc_attn_base.ptr,
                lw.hc_attn_scale.ptr,
                prev_pre,
                lw.attn_norm.ptr,
                self.d_h_coeff.ptr,
                self.d_pre_a.ptr,
                self.d_normed.ptr,
                mi,
                d as i32,
                tc.rms_norm_eps,
                tc.hc_eps,
                stream,
            );
            self.aux_stream.fork(stream);
            self.exl3_proj_aux(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, mi, 0, aux);
            cuda_ops::rad_cuda_kv_norm_rope_scatter_multi_f16(
                self.d_kv.ptr,
                lw.kv_norm.ptr,
                self.kv_caches[l].k_cache.ptr,
                mi,
                d_bases,
                d_pos,
                slot_ctx as i32,
                SW_SLOT_RING as i32,
                tc.head_dim as i32,
                tc.qk_rope_head_dim as i32,
                r_theta,
                r_orig,
                tc.rms_norm_eps,
                aux,
            );
            self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, mi, 0, stream);
            cuda_ops::rad_cuda_rms_norm_bf16w_wht128_f16(
                self.d_q_lora.ptr,
                lw.q_norm.ptr,
                lw.wq_b.suh.ptr,
                self.d_xrot.ptr,
                mi,
                tc.q_lora_rank as i32,
                tc.rms_norm_eps,
                self.wht_scale,
                stream,
            );
            self.exl3_proj_prerot(self.d_xrot.ptr, &lw.wq_b, self.d_q.ptr, mi, 0, stream);
            cuda_ops::rad_cuda_rope_yarn_multi_f16(
                self.d_q.ptr,
                std::ptr::null_mut(),
                mi,
                n_heads_local as i32,
                0,
                tc.head_dim as i32,
                tc.qk_rope_head_dim as i32,
                d_pos,
                r_theta,
                r_orig,
                1.0f32,
                stream,
            );
            self.aux_stream.join(stream);
        }
        if let Some(cs_idx) = self.comp_slots.iter().position(|s| s.layer_id == l) {
            let ratio = self.comp_slots[cs_idx].weights.ratio;
            self.exl3_proj(self.d_normed.ptr, &self.comp_slots[cs_idx].weights.wkv, self.d_kv.ptr, mi, 0, stream);
            if ratio == 1 {
                cuda_ops::rad_cuda_kv_norm_rope_scatter_multi_f16(
                    self.d_kv.ptr,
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
                cuda_ops::rad_cuda_kv_scatter_multi_f16(
                    self.d_kv.ptr,
                    rk.ptr,
                    mi,
                    d_bases,
                    d_pos,
                    slot_ctx as i32,
                    SW_SLOT_RING as i32,
                    tc.head_dim as i32,
                    stream,
                );
                self.exl3_proj(self.d_normed.ptr, wg, self.d_kv.ptr, mi, 0, stream);
                cuda_ops::rad_cuda_kv_scatter_multi_f16(
                    self.d_kv.ptr,
                    rg.ptr,
                    mi,
                    d_bases,
                    d_pos,
                    slot_ctx as i32,
                    SW_SLOT_RING as i32,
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
                    SW_SLOT_RING as i32,
                    tc.head_dim as i32,
                    tc.qk_rope_head_dim as i32,
                    r_theta,
                    r_orig,
                    tc.rms_norm_eps,
                    stream,
                );
            }
        }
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
        cuda_ops::rad_cuda_mqa_attn_sink_causal_multi_f16(
            self.d_q.ptr,
            self.kv_caches[l].k_cache.ptr,
            comp_ptr,
            sink_ptr,
            self.d_attn_out.ptr,
            mi,
            n_heads_local as i32,
            d_bases,
            d_pos,
            slot_ctx as i32,
            SW_SLOT_RING as i32,
            sw,
            comp_ratio,
            attn_scale,
            tc.qk_rope_head_dim as i32,
            r_theta,
            r_orig,
            stream,
        );
        self.enqueue_wo_proj(l, m, branch_dst, stream);
    }

    unsafe fn enqueue_update_mtp_multi_aux(&self, mtp: &DsparkMtp, mi: i32, slot_ctx: i32, aux: CudaStream) {
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size;
        let d_bases = self.d_multi_bases.ptr as *const i32;
        let d_pos = self.d_multi_pos.ptr as *const i32;
        self.exl3_proj_aux(mtp.d_taps_f16.ptr, &mtp.main_proj, mtp.d_main_proj.ptr, mi, 0, aux);
        cuda_ops::rad_cuda_rms_norm_bf16w_f16(mtp.d_main_proj.ptr, mtp.main_norm.ptr, mtp.d_main_x.ptr, mi, d as i32, tc.rms_norm_eps / 256.0f32, aux);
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
                SW_SLOT_RING as i32,
                tc.head_dim as i32,
                tc.qk_rope_head_dim as i32,
                tc.rope_theta,
                0,
                tc.rms_norm_eps,
                aux,
            );
        }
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
            cuda_ops::rad_cuda_embed_to_mhc_f16(
                self.embed.ptr,
                self.d_tok_ids.ptr as *const i32,
                self.d_streams.ptr,
                mi,
                d as i32,
                stream,
            );
        }

        let rdma_ptrs = comm.rdma_ptrs();
        let (branch_dst0, branch_dst1) = (rdma_ptrs.map(|(s, _)| s).unwrap_or(self.d_branch_out.ptr), comm.rdma_ptrs_slot(1).map(|(s, _)| s).unwrap_or(self.d_branch_out.ptr));
        let graph_ok = use_graph && self.engram_layers.is_empty() && rdma_ptrs.is_some();

        for l in 0..self.layers.len() {
            if graph_ok {
                let gkey = (l, m, slot_ctx);
                if !self.attn_multi_graphs.contains_key(&gkey) {
                    let prev_mix = if l > 0 {
                        comm.rdma_ptrs_slot(1).map(|(s, r)| (s as *const c_void, r as *const c_void))
                    } else {
                        None
                    };
                    let g = unsafe {
                        CudaCapturedGraph::capture(|gs| {
                            self.enqueue_attn_half_multi(l, m, slot_ctx, prev_mix, branch_dst0, gs);
                        })
                    }
                    .map_err(CudaFail)?;
                    self.attn_multi_graphs.insert(gkey, g);
                }
                self.attn_multi_graphs.get(&gkey).unwrap().launch_on(stream).map_err(CudaFail)?;
            } else {
                unsafe {
                    self.enqueue_attn_half_multi(l, m, slot_ctx, None, branch_dst0, stream);
                }
            }
            let pf0 = Some((self.layers[l].shared_w1.trellis.ptr as *const c_void, self.layers[l].shared_w1.trellis.len));
            let (b_self, b_peer) = self.exchange_branch_slot_pf(m, 0, pf0, comm)?;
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
            let (b_self2, b_peer2) = self.exchange_branch_slot_pf(m, 1, pf1, comm)?;
            if !(graph_ok && l + 1 < self.layers.len()) {
                unsafe {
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
        let use_graph = !no_graph && self.engram_layers.is_empty() && rdma_ptrs.is_some();
        self.forward_multi_layers(tokens, slot_bases, slot_pos, slot_ctx, use_graph, comm)?;

        let has_mtp = self.mtp.is_some();
        if use_graph {
            let hkey = (m, slot_ctx);
            if !self.head_multi_graphs.contains_key(&hkey) {
                let g = unsafe {
                    CudaCapturedGraph::capture(|gs| {
                        if has_mtp {
                            self.aux_stream.fork(gs);
                            if let Some(ref mtp) = self.mtp {
                                self.enqueue_update_mtp_multi_aux(mtp, mi, slot_ctx as i32, self.aux_stream.stream);
                            }
                        }
                        self.exl3_proj(self.d_normed.ptr, &self.head, self.d_logits.ptr, mi, 0, gs);
                        cuda_ops::rad_cuda_argmax_f16(
                            self.d_logits.ptr,
                            self.d_arg_vals.ptr,
                            self.d_arg_ids.ptr,
                            self.d_best_val.ptr,
                            self.d_best_id.ptr,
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
                self.head_multi_graphs.insert(hkey, g);
            }
            self.head_multi_graphs.get(&hkey).unwrap().launch_on(stream).map_err(CudaFail)?;
        } else {
            unsafe {
                if has_mtp {
                    self.aux_stream.fork(stream);
                    if let Some(ref mtp) = self.mtp {
                        self.enqueue_update_mtp_multi_aux(mtp, mi, slot_ctx as i32, self.aux_stream.stream);
                    }
                }
                self.exl3_proj(self.d_normed.ptr, &self.head, self.d_logits.ptr, mi, 0, stream);
                cuda_ops::rad_cuda_argmax_f16(
                    self.d_logits.ptr,
                    self.d_arg_vals.ptr,
                    self.d_arg_ids.ptr,
                    self.d_best_val.ptr,
                    self.d_best_id.ptr,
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
        anyhow::ensure!(m > 0 && m <= MAX_BATCH && slot_bases.len() == m && slot_pos.len() == m && n_out > 0 && n_out <= MAX_DECODE_BATCH);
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
            self.exl3_proj(self.d_branch_out.ptr, &self.head, self.d_logits.ptr, n_out as i32, 0, stream);
            cuda_ops::rad_cuda_argmax_f16(
                self.d_logits.ptr,
                self.d_arg_vals.ptr,
                self.d_arg_ids.ptr,
                self.d_best_val.ptr,
                self.d_best_id.ptr,
                n_out as i32,
                self.head.n as i32,
                stream,
            );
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

    pub fn draft_dspark_multi(
        &mut self,
        anchors: &[i32],
        slot_bases: &[i32],
        slot_pos: &[i32],
        slot_ctx: usize,
        n_draft: usize,
        comm: &mut Tp2Comm,
    ) -> Result<Vec<Vec<i32>>> {
        let n_users = anchors.len();
        let Some(mtp) = self.mtp.take() else {
            return Ok(anchors.iter().map(|&a| vec![a]).collect());
        };
        let tc = self.cfg.text_config.clone();
        let d = tc.hidden_size;
        let blk = tc.dspark_block_size.max(2).min(8);
        let m_tot = n_users * blk;
        let mi = m_tot as i32;
        let n_heads_local = tc.num_attention_heads / self.world;
        let groups_local = tc.o_groups / self.world;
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

        let mut draft_in = vec![tc.dspark_noise_token_id; m_tot];
        let mut mr_pos = vec![0i32; m_tot];
        for u in 0..n_users {
            draft_in[u * blk] = anchors[u];
            for j in 0..blk {
                mr_pos[u * blk + j] = slot_pos[u] + j as i32;
            }
        }
        let tok_bytes = unsafe { std::slice::from_raw_parts(draft_in.as_ptr() as *const u8, m_tot * 4) };
        let base_bytes = unsafe { std::slice::from_raw_parts(slot_bases.as_ptr() as *const u8, n_users * 4) };
        let pos_bytes = unsafe { std::slice::from_raw_parts(mr_pos.as_ptr() as *const u8, m_tot * 4) };
        let pos0_bytes = unsafe { std::slice::from_raw_parts(slot_pos.as_ptr() as *const u8, n_users * 4) };
        let anc_bytes = unsafe { std::slice::from_raw_parts(anchors.as_ptr() as *const u8, n_users * 4) };
        self.d_tok_ids.copy_from(tok_bytes, Some(stream)).map_err(CudaFail)?;
        let prev_off = MAX_BATCH * 4;
        self.d_tok_ids.copy_from_offset(prev_off, anc_bytes, Some(stream)).map_err(CudaFail)?;
        self.d_multi_bases.copy_from(base_bytes, Some(stream)).map_err(CudaFail)?;
        self.d_multi_pos.copy_from(pos_bytes, Some(stream)).map_err(CudaFail)?;
        self.d_gather_idx.copy_from(pos0_bytes, Some(stream)).map_err(CudaFail)?;

        let d_bases = self.d_multi_bases.ptr as *const i32;
        let d_pos = self.d_multi_pos.ptr as *const i32;
        let d_pos0 = self.d_gather_idx.ptr as *const i32;
        let d_prev_ptr = unsafe { (self.d_tok_ids.ptr as *const u8).add(prev_off) as *const i32 };

        unsafe {
            cuda_ops::rad_cuda_embed_to_mhc_f16(
                self.embed.ptr,
                self.d_tok_ids.ptr as *const i32,
                self.d_streams.ptr,
                mi,
                d as i32,
                stream,
            );
        }

        for l in 0..mtp.layers.len() {
            if use_graph {
                let gkey = (l, n_users, slot_ctx);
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
                            cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_attn_fn.ptr, lw.hc_attn_base.ptr, lw.hc_attn_scale.ptr, prev_pre, lw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, self.d_normed.ptr, mi, d as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                            self.aux_stream.fork(gs);
                            self.exl3_proj_aux(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, mi, 0, aux);
                            cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, mi, tc.head_dim as i32, tc.rms_norm_eps, aux);
                            self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, mi, 0, gs);
                            cuda_ops::rad_cuda_rms_norm_bf16w_wht128_f16(self.d_q_lora.ptr, lw.q_norm.ptr, lw.wq_b.suh.ptr, self.d_xrot.ptr, mi, tc.q_lora_rank as i32, tc.rms_norm_eps, self.wht_scale, gs);
                            self.exl3_proj_prerot(self.d_xrot.ptr, &lw.wq_b, self.d_q.ptr, mi, 0, gs);
                            self.aux_stream.join(gs);
                            cuda_ops::rad_cuda_rope_yarn_multi_f16(self.d_q.ptr, self.d_kv_normed.ptr, mi, n_heads_local as i32, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, d_pos, tc.rope_theta, 0, 1.0f32, gs);
                            let sink_ptr = (lw.attn_sink.ptr as *const f32).add(self.rank * n_heads_local);
                            cuda_ops::rad_cuda_mqa_attn_sink_dspark_multi_f16(
                                self.d_q.ptr,
                                mtp.kv_caches[l].k_cache.ptr,
                                self.d_kv_normed.ptr,
                                sink_ptr,
                                self.d_attn_out.ptr,
                                n_users as i32,
                                blk as i32,
                                n_heads_local as i32,
                                d_bases,
                                d_pos0,
                                slot_ctx as i32,
                                SW_SLOT_RING as i32,
                                tc.sliding_window as i32,
                                attn_scale,
                                tc.qk_rope_head_dim as i32,
                                tc.rope_theta,
                                gs,
                            );
                            let s0 = &lw.wo_a_slices[0];
                            cuda_ops::rad_cuda_exl3_batched_group_mma_f16(
                                self.d_attn_out.ptr,
                                lw.d_wo_a_trel.ptr as *const *const c_void,
                                lw.d_wo_a_suh.ptr as *const *const c_void,
                                lw.d_wo_a_svh.ptr as *const *const c_void,
                                self.d_z_scratch.ptr,
                                self.d_wo_mid.ptr,
                                self.d_xrot.ptr,
                                mi,
                                groups_local as i32,
                                s0.k as i32,
                                s0.n as i32,
                                s0.bits as i32,
                                self.wht_scale,
                                gs,
                            );
                            self.exl3_proj(self.d_wo_mid.ptr, &lw.wo_b, branch_dst0, mi, 0, gs);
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
                    cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_attn_fn.ptr, lw.hc_attn_base.ptr, lw.hc_attn_scale.ptr, prev_pre, lw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, self.d_normed.ptr, mi, d as i32, tc.rms_norm_eps, tc.hc_eps, stream);
                    self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, mi, 0, stream);
                    cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_q_lora.ptr, lw.q_norm.ptr, self.d_q_normed.ptr, mi, tc.q_lora_rank as i32, tc.rms_norm_eps, stream);
                    self.exl3_proj(self.d_q_normed.ptr, &lw.wq_b, self.d_q.ptr, mi, 0, stream);
                    self.exl3_proj(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, mi, 0, stream);
                    cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, mi, tc.head_dim as i32, tc.rms_norm_eps, stream);
                    cuda_ops::rad_cuda_rope_yarn_multi_f16(self.d_q.ptr, self.d_kv_normed.ptr, mi, n_heads_local as i32, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, d_pos, tc.rope_theta, 0, 1.0f32, stream);
                    let sink_ptr = (lw.attn_sink.ptr as *const f32).add(self.rank * n_heads_local);
                    cuda_ops::rad_cuda_mqa_attn_sink_dspark_multi_f16(
                        self.d_q.ptr,
                        mtp.kv_caches[l].k_cache.ptr,
                        self.d_kv_normed.ptr,
                        sink_ptr,
                        self.d_attn_out.ptr,
                        n_users as i32,
                        blk as i32,
                        n_heads_local as i32,
                        d_bases,
                        d_pos0,
                        slot_ctx as i32,
                        SW_SLOT_RING as i32,
                        tc.sliding_window as i32,
                        attn_scale,
                        tc.qk_rope_head_dim as i32,
                        tc.rope_theta,
                        stream,
                    );
                    let s0 = &lw.wo_a_slices[0];
                    cuda_ops::rad_cuda_exl3_batched_group_mma_f16(
                        self.d_attn_out.ptr,
                        lw.d_wo_a_trel.ptr as *const *const c_void,
                        lw.d_wo_a_suh.ptr as *const *const c_void,
                        lw.d_wo_a_svh.ptr as *const *const c_void,
                        self.d_z_scratch.ptr,
                        self.d_wo_mid.ptr,
                        self.d_xrot.ptr,
                        mi,
                        groups_local as i32,
                        s0.k as i32,
                        s0.n as i32,
                        s0.bits as i32,
                        self.wht_scale,
                        stream,
                    );
                    self.exl3_proj(self.d_wo_mid.ptr, &lw.wo_b, branch_dst0, mi, 0, stream);
                }
            }
            let pf0 = Some((mtp.layers[l].shared_w1.trellis.ptr as *const c_void, mtp.layers[l].shared_w1.trellis.len));
            let (b_self, b_peer) = self.exchange_branch_slot_pf(m_tot, 0, pf0, comm)?;
            if use_graph {
                let fkey = (l, n_users);
                if !self.mtp_multi_ffn_graphs.contains_key(&fkey) {
                    let g = unsafe {
                        CudaCapturedGraph::capture(|gs| {
                            let lw = &mtp.layers[l];
                            let aux = self.aux_stream.stream;
                            cuda_ops::rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(self.d_streams.ptr, b_self, b_peer, lw.hc_ffn_fn.ptr, lw.hc_ffn_base.ptr, lw.hc_ffn_scale.ptr, self.d_pre_a.ptr, lw.ffn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_b.ptr, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                            let tk = tc.dspark_num_experts_per_tok as i32;
                            let inter = lw.experts[0].w1.n as i32;
                            let bits = lw.experts[0].w1.bits as i32;
                            let bits2 = lw.experts[0].w2.bits as i32;
                            let bits3 = lw.experts[0].w3.bits as i32;
                            let exp_start = lw.expert_start as i32;
                            let n_local = lw.experts.len() as i32;
                            self.aux_stream.fork(gs);
                            self.exl3_proj_aux(self.d_normed.ptr, &lw.shared_w1, self.d_shared_g.ptr, mi, 0, aux);
                            self.exl3_proj_swiglu_aux(self.d_normed.ptr, &lw.shared_w3, self.d_shared_g.ptr, lw.shared_w2.suh.ptr, self.d_shared_g.ptr, mi, tc.swiglu_limit, aux);
                            self.exl3_proj_prerot_aux(self.d_shared_g.ptr, &lw.shared_w2, self.d_shared_out.ptr, mi, 0, aux);
                            cuda_ops::rad_cuda_moe_route_sqrtsoftplus(self.d_normed.ptr, lw.gate_w.ptr, lw.gate_bias.ptr, self.d_gate_raw.ptr, self.d_gate_sel.ptr, self.d_topk_ids.ptr, self.d_topk_weights.ptr, mi, tc.dspark_n_routed_experts as i32, d as i32, tk, tc.routed_scaling_factor, gs);
                            cuda_ops::rad_cuda_exl3_moe_mma_f16(self.d_normed.ptr, lw.d_w1_trel.ptr as *const *const c_void, lw.d_w1_suh.ptr as *const *const c_void, lw.d_w1_svh.ptr as *const *const c_void, std::ptr::null(), self.d_topk_ids.ptr as *const i32, self.d_z_scratch.ptr, std::ptr::null(), self.d_moe_gate.ptr, self.d_moe_outs.ptr, tk, mi, d as i32, inter, bits, self.wht_scale, tc.swiglu_limit, 0, exp_start, n_local, 0, gs);
                            cuda_ops::rad_cuda_exl3_moe_mma_f16(self.d_normed.ptr, lw.d_w3_trel.ptr as *const *const c_void, lw.d_w3_suh.ptr as *const *const c_void, lw.d_w3_svh.ptr as *const *const c_void, lw.d_w2_suh.ptr as *const *const c_void, self.d_topk_ids.ptr as *const i32, self.d_z_scratch.ptr, self.d_moe_gate.ptr, self.d_moe_act.ptr, self.d_moe_outs.ptr, tk, mi, d as i32, inter, bits3, self.wht_scale, tc.swiglu_limit, 0, exp_start, n_local, 1, gs);
                            cuda_ops::rad_cuda_exl3_moe_mma_f16(self.d_moe_act.ptr, lw.d_w2_trel.ptr as *const *const c_void, std::ptr::null(), lw.d_w2_svh.ptr as *const *const c_void, std::ptr::null(), self.d_topk_ids.ptr as *const i32, self.d_z_scratch.ptr, std::ptr::null(), self.d_moe_outs.ptr, self.d_moe_act.ptr, tk, mi, inter, d as i32, bits2, self.wht_scale, tc.swiglu_limit, 1, exp_start, n_local, 1, gs);
                            self.aux_stream.join(gs);
                            cuda_ops::rad_cuda_moe_weighted_sum_f16(self.d_moe_outs.ptr, self.d_topk_weights.ptr as *const f32, self.d_topk_ids.ptr as *const i32, self.d_shared_out.ptr, branch_dst1, mi, tk, d as i32, exp_start, n_local, gs);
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
                    cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_ffn_fn.ptr, lw.hc_ffn_base.ptr, lw.hc_ffn_scale.ptr, self.d_pre_a.ptr, lw.ffn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_b.ptr, self.d_normed.ptr, mi, d as i32, tc.rms_norm_eps, tc.hc_eps, stream);
                    let tk = tc.dspark_num_experts_per_tok as i32;
                    let inter = lw.experts[0].w1.n as i32;
                    let bits = lw.experts[0].w1.bits as i32;
                    let bits2 = lw.experts[0].w2.bits as i32;
                    let bits3 = lw.experts[0].w3.bits as i32;
                    let exp_start = lw.expert_start as i32;
                    let n_local = lw.experts.len() as i32;
                    cuda_ops::rad_cuda_moe_route_sqrtsoftplus(self.d_normed.ptr, lw.gate_w.ptr, lw.gate_bias.ptr, self.d_gate_raw.ptr, self.d_gate_sel.ptr, self.d_topk_ids.ptr, self.d_topk_weights.ptr, mi, tc.dspark_n_routed_experts as i32, d as i32, tk, tc.routed_scaling_factor, stream);
                    self.exl3_proj(self.d_normed.ptr, &lw.shared_w1, self.d_shared_g.ptr, mi, 0, stream);
                    self.exl3_proj_swiglu(self.d_normed.ptr, &lw.shared_w3, self.d_shared_g.ptr, lw.shared_w2.suh.ptr, self.d_shared_g.ptr, mi, tc.swiglu_limit, stream);
                    self.exl3_proj_prerot(self.d_shared_g.ptr, &lw.shared_w2, self.d_shared_out.ptr, mi, 0, stream);
                    cuda_ops::rad_cuda_exl3_moe_mma_f16(self.d_normed.ptr, lw.d_w1_trel.ptr as *const *const c_void, lw.d_w1_suh.ptr as *const *const c_void, lw.d_w1_svh.ptr as *const *const c_void, std::ptr::null(), self.d_topk_ids.ptr as *const i32, self.d_z_scratch.ptr, std::ptr::null(), self.d_moe_gate.ptr, self.d_moe_outs.ptr, tk, mi, d as i32, inter, bits, self.wht_scale, tc.swiglu_limit, 0, exp_start, n_local, 0, stream);
                    cuda_ops::rad_cuda_exl3_moe_mma_f16(self.d_normed.ptr, lw.d_w3_trel.ptr as *const *const c_void, lw.d_w3_suh.ptr as *const *const c_void, lw.d_w3_svh.ptr as *const *const c_void, lw.d_w2_suh.ptr as *const *const c_void, self.d_topk_ids.ptr as *const i32, self.d_z_scratch.ptr, self.d_moe_gate.ptr, self.d_moe_act.ptr, self.d_moe_outs.ptr, tk, mi, d as i32, inter, bits3, self.wht_scale, tc.swiglu_limit, 0, exp_start, n_local, 1, stream);
                    cuda_ops::rad_cuda_exl3_moe_mma_f16(self.d_moe_act.ptr, lw.d_w2_trel.ptr as *const *const c_void, std::ptr::null(), lw.d_w2_svh.ptr as *const *const c_void, std::ptr::null(), self.d_topk_ids.ptr as *const i32, self.d_z_scratch.ptr, std::ptr::null(), self.d_moe_outs.ptr, self.d_moe_act.ptr, tk, mi, inter, d as i32, bits2, self.wht_scale, tc.swiglu_limit, 1, exp_start, n_local, 1, stream);
                    cuda_ops::rad_cuda_moe_weighted_sum_f16(self.d_moe_outs.ptr, self.d_topk_weights.ptr as *const f32, self.d_topk_ids.ptr as *const i32, self.d_shared_out.ptr, branch_dst1, mi, tk, d as i32, exp_start, n_local, stream);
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

        let n_steps = n_draft.clamp(1, blk);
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
        if use_graph {
            let hkey = (n_users, n_steps);
            if !self.mtp_multi_head_graphs.contains_key(&hkey) {
                let (rs, rr) = comm.rdma_ptrs_slot(1).unwrap();
                let g = unsafe {
                    CudaCapturedGraph::capture(|gs| {
                        cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(self.d_streams.ptr, rs, rr, self.d_h_coeff.ptr as *const f32, self.d_pre_b.ptr, mtp.final_norm.ptr, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                        if n_steps < blk {
                            cuda_ops::rad_cuda_gather_rows_f16(self.d_normed.ptr, self.d_branch_out.ptr, self.d_gather_idx.ptr as *const i32, n_head as i32, d as i32, gs);
                            self.exl3_proj(self.d_branch_out.ptr, &self.head, self.d_logits.ptr, n_head as i32, 0, gs);
                        } else {
                            self.exl3_proj(self.d_normed.ptr, &self.head, self.d_logits.ptr, mi, 0, gs);
                        }
                    })
                }
                .map_err(CudaFail)?;
                self.mtp_multi_head_graphs.insert(hkey, g);
            }
            self.mtp_multi_head_graphs.get(&hkey).unwrap().launch_on(stream).map_err(CudaFail)?;
        } else {
            unsafe {
                if n_steps < blk {
                    cuda_ops::rad_cuda_gather_rows_f16(self.d_normed.ptr, self.d_branch_out.ptr, self.d_gather_idx.ptr as *const i32, n_head as i32, d as i32, stream);
                    self.exl3_proj(self.d_branch_out.ptr, &self.head, self.d_logits.ptr, n_head as i32, 0, stream);
                } else {
                    self.exl3_proj(self.d_normed.ptr, &self.head, self.d_logits.ptr, mi, 0, stream);
                }
            }
        }

        let mut outs: Vec<Vec<i32>> = anchors.iter().map(|&a| {
            let mut v = Vec::with_capacity(n_steps + 1);
            v.push(a);
            v
        }).collect();
        for j in 0..n_steps {
            if j > 0 {
                let prevs: Vec<i32> = outs.iter().map(|v| *v.last().unwrap()).collect();
                let pb = unsafe { std::slice::from_raw_parts(prevs.as_ptr() as *const u8, n_users * 4) };
                self.d_tok_ids.copy_from_offset(prev_off, pb, Some(stream)).map_err(CudaFail)?;
            }
            unsafe {
                cuda_ops::rad_cuda_markov_argmax_multi_f16(
                    self.d_logits.ptr,
                    mtp.markov_head.ptr,
                    mtp.markov_embed.ptr,
                    d_prev_ptr,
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
            rad_cuda::sync_stream(stream).map_err(CudaFail)?;
            let mut bvals = self.d_best_val.as_f32_slice()[..n_users].to_vec();
            let mut bids: Vec<i32> = unsafe { std::slice::from_raw_parts(self.d_best_id.ptr as *const i32, n_users) }.to_vec();
            for id in &mut bids {
                *id += offset;
            }
            comm.all_reduce_argmax(&mut bvals, &mut bids)?;
            for u in 0..n_users {
                outs[u].push(bids[u]);
            }
        }
        self.mtp = Some(mtp);
        Ok(outs)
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
        comm: &mut Tp2Comm,
    ) -> Result<Vec<Vec<i32>>> {
        let n_users = anchors.len();
        let mut flat = Vec::with_capacity(2 + 3 * n_users);
        flat.push(slot_ctx as i32);
        flat.push(n_draft as i32);
        flat.extend_from_slice(anchors);
        flat.extend_from_slice(slot_bases);
        flat.extend_from_slice(slot_pos);
        comm.broadcast_cmd_i32_vec(12u32, &flat)?;
        self.draft_dspark_multi(anchors, slot_bases, slot_pos, slot_ctx, n_draft, comm)
    }
}
