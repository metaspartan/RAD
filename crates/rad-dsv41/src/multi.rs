use anyhow::Result;
use core::ffi::c_void;
use rad_cuda::comm::Tp2Comm;
use rad_cuda::{CudaCapturedGraph, CudaFail, CudaStream};
use crate::cuda_ops;
use crate::engine::{Dsv41Engine, MAX_DECODE_BATCH};

impl Dsv41Engine {
    pub fn set_kv_slot(&mut self, base: usize, ctx: usize) {
        self.kv_slot_base = base;
        self.kv_slot_ctx = ctx.min(self.max_ctx.saturating_sub(base)).max(1);
    }

    pub fn set_kv_slot_synced(&mut self, base: usize, ctx: usize, comm: &mut Tp2Comm) -> Result<()> {
        let mut cmd = 9u32;
        comm.broadcast_u32(&mut cmd)?;
        let mut args = [base as u32, ctx as u32];
        comm.broadcast_u32_array(&mut args)?;
        self.set_kv_slot(base, ctx);
        Ok(())
    }

    pub fn set_pos_synced(&mut self, pos: usize, ctx_row: usize, comm: &mut Tp2Comm) -> Result<()> {
        let mut cmd = 3u32;
        comm.broadcast_u32(&mut cmd)?;
        let mut args = [pos as u32, ctx_row as u32];
        comm.broadcast_u32_array(&mut args)?;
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
            self.aux_stream.join(stream);
        } else {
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
            self.aux_stream.join(stream);
        }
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
                    tc.head_dim as i32,
                    tc.qk_rope_head_dim as i32,
                    r_theta,
                    r_orig,
                    tc.rms_norm_eps,
                    stream,
                );
            } else {
                cuda_ops::rad_cuda_kv_scatter_multi_f16(
                    self.d_kv.ptr,
                    self.comp_slots[cs_idx].raw_kv.ptr,
                    mi,
                    d_bases,
                    d_pos,
                    slot_ctx as i32,
                    tc.head_dim as i32,
                    stream,
                );
                if let (Some(ref wg), Some(ref rg)) = (&self.comp_slots[cs_idx].weights.wgate, &self.comp_slots[cs_idx].raw_gate) {
                    self.exl3_proj(self.d_normed.ptr, wg, self.d_kv.ptr, mi, 0, stream);
                    cuda_ops::rad_cuda_kv_scatter_multi_f16(
                        self.d_kv.ptr,
                        rg.ptr,
                        mi,
                        d_bases,
                        d_pos,
                        slot_ctx as i32,
                        tc.head_dim as i32,
                        stream,
                    );
                    cuda_ops::rad_cuda_csa2_compress_pair_multi_f16(
                        self.comp_slots[cs_idx].raw_kv.ptr,
                        rg.ptr,
                        self.comp_slots[cs_idx].weights.norm.ptr,
                        self.comp_slots[cs_idx].comp_kv.ptr,
                        mi,
                        d_bases,
                        d_pos,
                        tc.head_dim as i32,
                        tc.qk_rope_head_dim as i32,
                        r_theta,
                        r_orig,
                        tc.rms_norm_eps,
                        stream,
                    );
                }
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
            sw,
            comp_ratio,
            attn_scale,
            stream,
        );
        cuda_ops::rad_cuda_rope_yarn_multi_f16(
            self.d_attn_out.ptr,
            std::ptr::null_mut(),
            mi,
            n_heads_local as i32,
            0,
            tc.head_dim as i32,
            tc.qk_rope_head_dim as i32,
            d_pos,
            r_theta,
            r_orig,
            -1.0f32,
            stream,
        );
        self.enqueue_wo_proj(l, m, branch_dst, stream);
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
        let tc = self.cfg.text_config.clone();
        let d = tc.hidden_size;
        let stream: CudaStream = std::ptr::null_mut();

        let tok_bytes = unsafe { std::slice::from_raw_parts(tokens.as_ptr() as *const u8, m * 4) };
        let base_bytes = unsafe { std::slice::from_raw_parts(slot_bases.as_ptr() as *const u8, m * 4) };
        let pos_bytes = unsafe { std::slice::from_raw_parts(slot_pos.as_ptr() as *const u8, m * 4) };
        self.d_tok_ids.as_bytes_mut()[..m * 4].copy_from_slice(tok_bytes);
        self.d_multi_bases.as_bytes_mut()[..m * 4].copy_from_slice(base_bytes);
        self.d_multi_pos.as_bytes_mut()[..m * 4].copy_from_slice(pos_bytes);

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
        let branch_dst = rdma_ptrs.map(|(s, _)| s).unwrap_or(self.d_branch_out.ptr);
        let use_graph = self.engram_layers.is_empty() && rdma_ptrs.is_some();

        for l in 0..self.layers.len() {
            if use_graph {
                let gkey = (l, m, slot_ctx);
                if !self.attn_multi_graphs.contains_key(&gkey) {
                    let prev_mix = if l > 0 {
                        rdma_ptrs.map(|(s, r)| (s as *const c_void, r as *const c_void))
                    } else {
                        None
                    };
                    let g = unsafe {
                        CudaCapturedGraph::capture(|gs| {
                            self.enqueue_attn_half_multi(l, m, slot_ctx, prev_mix, branch_dst, gs);
                        })
                    }
                    .map_err(CudaFail)?;
                    self.attn_multi_graphs.insert(gkey, g);
                }
                self.attn_multi_graphs.get(&gkey).unwrap().launch_on(stream).map_err(CudaFail)?;
            } else {
                unsafe {
                    self.enqueue_attn_half_multi(l, m, slot_ctx, None, branch_dst, stream);
                }
            }
            let (b_self, b_peer) = self.exchange_branch(m, comm)?;
            if use_graph {
                let gkey = (l, m);
                if !self.ffn_graphs.contains_key(&gkey) {
                    let g = unsafe {
                        CudaCapturedGraph::capture(|gs| {
                            self.enqueue_ffn_half(l, mi, b_self, b_peer, branch_dst, gs);
                        })
                    }
                    .map_err(CudaFail)?;
                    self.ffn_graphs.insert(gkey, g);
                }
                self.ffn_graphs.get(&gkey).unwrap().launch_on(stream).map_err(CudaFail)?;
            } else {
                unsafe {
                    self.enqueue_ffn_half(l, mi, b_self, b_peer, branch_dst, stream);
                }
            }
            let (b_self2, b_peer2) = self.exchange_branch(m, comm)?;
            if !(use_graph && l + 1 < self.layers.len()) {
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

        if use_graph {
            if !self.head_multi_graphs.contains_key(&m) {
                let g = unsafe {
                    CudaCapturedGraph::capture(|gs| {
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
                    })
                }
                .map_err(CudaFail)?;
                self.head_multi_graphs.insert(m, g);
            }
            self.head_multi_graphs.get(&m).unwrap().launch_on(stream).map_err(CudaFail)?;
        } else {
            unsafe {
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

    pub fn step_multi_synced(
        &mut self,
        tokens: &[i32],
        slot_bases: &[i32],
        slot_pos: &[i32],
        slot_ctx: usize,
        comm: &mut Tp2Comm,
    ) -> Result<Vec<i32>> {
        let m = tokens.len();
        let mut cmd = 10u32;
        comm.broadcast_u32(&mut cmd)?;
        let mut flat = Vec::with_capacity(m * 3 + 1);
        flat.push(slot_ctx as i32);
        flat.extend_from_slice(tokens);
        flat.extend_from_slice(slot_bases);
        flat.extend_from_slice(slot_pos);
        comm.broadcast_i32_vec(&mut flat)?;
        self.step_multi(tokens, slot_bases, slot_pos, slot_ctx, comm)
    }
}
