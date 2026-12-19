use super::*;

impl UBTreeDrafter {
    fn enqueue_draft_multi_body(
        &self,
        s: HipStream,
        seqs: &[usize],
        pos0s: &[usize],
        bs: usize,
        target: &StandardLlm,
        use_dpos: bool,
        run_screen_select: bool,
        use_dev_ptrs: bool,
    ) -> Result<bool> {
        let n_users = seqs.len();
        let depth_count = bs - 1;
        let b_tot = n_users * bs;
        let n_pred = n_users * depth_count;
        let n_embd = self.n_embd;
        let n_embd_i = n_embd as i32;
        let q_dim = self.n_head * self.dh;
        let kv_dim = self.n_head_kv * self.dh;
        let d_mp_base = self.d_multi_ptrs.ptr as *const u64;

        target.embed_tokens_raw_into_dev_on(s, self.d_toks.ptr as *const i32, self.x.ptr as *mut f32, b_tot)?;
        let can_fuse_q8 = !cfg!(target_os = "macos") && n_embd <= 8192 && (n_embd & 31) == 0;
        let can_act_q8 = !cfg!(target_os = "macos") && (self.n_ff & 31) == 0;
        let anc_ptr = if self.is_causal { self.d_causal_anc.ptr as *const u64 } else { std::ptr::null() };
        let gs = self.conv_group_size as i32;
        let mut pending_delta = false;

        for (li, l) in self.layers.iter().enumerate() {
            let has_aconv = l.attn_conv_proj.is_some() && l.attn_conv_base.is_some();
            let attn_q8 = matches!(l.wq.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
            let attn_fuse = if !has_aconv && attn_q8 && can_fuse_q8 { 1 } else { 0 };
            let delta_in = if pending_delta { self.proj_out.ptr as *const f32 } else { std::ptr::null() };
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(s, self.x.ptr as *mut f32, delta_in, std::ptr::null(), l.input_norm.ptr as *const f32, self.x_norm.ptr as *mut f32, self.xq_buf.ptr, n_embd_i, b_tot as i32, self.eps, 0.0, attn_fuse);
            }
            let attn_in_ptr = if let (Some(ref cp), Some(ref cb)) = (&l.attn_conv_proj, &l.attn_conv_base) {
                cp.matmul(s, self.x_norm.ptr as *const f32, self.xq_buf.ptr, self.dyn_buf.ptr as *mut f32, b_tot)?;
                unsafe {
                    ops::rad_dflash2_conv(s, self.x_norm.ptr as *const f32, self.dyn_buf.ptr as *const f32, cb.ptr as *const f32, self.x_conv.ptr as *mut f32, n_embd_i, bs as i32, gs, 0, b_tot as i32);
                    if attn_q8 {
                        ops::rad_quantize_q8_1(s, self.x_conv.ptr as *const f32, self.xq_buf.ptr, n_embd_i, b_tot as i32);
                    }
                }
                self.x_conv.ptr as *const f32
            } else {
                if attn_q8 && attn_fuse == 0 {
                    unsafe { ops::rad_quantize_q8_1(s, self.x_norm.ptr as *const f32, self.xq_buf.ptr, n_embd_i, b_tot as i32); }
                }
                self.x_norm.ptr as *const f32
            };
            let max_ubt_b = if cfg!(target_os = "macos") { 1024 } else { 128 };
            let mut qkv_done = false;
            if b_tot >= 2 && b_tot <= max_ubt_b && matches!(l.wq.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && l.wq.fmt == l.wk.fmt && l.wq.fmt == l.wv.fmt && l.wq.bias.is_none() && l.wk.bias.is_none() && l.wv.bias.is_none() {
                let k_arg = if l.wq.fmt == LinearFormat::Q8_0 { -(l.wq.n_in as i32) } else { l.wq.n_in as i32 };
                qkv_done = unsafe {
                    ops_ext::rad_llm_qkv_q4_b4(s, l.wq.w.ptr as *const u8, l.wk.w.ptr as *const u8, l.wv.w.ptr as *const u8, self.xq_buf.ptr, self.q_buf.ptr as *mut f32, self.k_buf.ptr as *mut f32, self.v_buf.ptr as *mut f32, l.wq.n_out as i32, l.wk.n_out as i32, k_arg, b_tot as i32) == 0
                };
            }
            if !qkv_done {
                l.wq.matmul_prequant(s, self.xq_buf.ptr, attn_in_ptr, self.q_buf.ptr as *mut f32, b_tot)?;
                l.wk.matmul_prequant(s, self.xq_buf.ptr, attn_in_ptr, self.k_buf.ptr as *mut f32, b_tot)?;
                l.wv.matmul_prequant(s, self.xq_buf.ptr, attn_in_ptr, self.v_buf.ptr as *mut f32, b_tot)?;
            }
            let qn_ptr = l.q_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
            let kn_ptr = l.k_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
            let swa_w = self.swa_windows.get(li).copied().unwrap_or(0);
            let mut qk_batched = false;
            let mut gqa_batched = false;
            if n_users >= 1 && n_users <= 256 && self.dh <= 256 {
                let mut kc_ptrs = vec![std::ptr::null_mut::<u16>(); n_users];
                let mut vc_ptrs = vec![std::ptr::null_mut::<u16>(); n_users];
                let mut offs_i = vec![0i32; n_users];
                let mut lens_i = vec![0i32; n_users];
                let mut caps_i = vec![0i32; n_users];
                let mut p0_i = vec![0i32; n_users];
                for u in 0..n_users {
                    let (kc, vc, cap_ctx) = self.slot_kv_ptrs(seqs[u], li);
                    kc_ptrs[u] = kc;
                    vc_ptrs[u] = vc;
                    offs_i[u] = (u * bs) as i32;
                    lens_i[u] = bs as i32;
                    caps_i[u] = if use_dev_ptrs { self.max_ctx as i32 } else { cap_ctx as i32 };
                    p0_i[u] = pos0s[u] as i32;
                }
                let (kc_arg, vc_arg, nu_arg) = if use_dev_ptrs {
                    unsafe {
                        (
                            d_mp_base.add(li * 32) as *const *mut u16,
                            d_mp_base.add(li * 32 + 16) as *const *mut u16,
                            -(n_users as i32),
                        )
                    }
                } else {
                    (kc_ptrs.as_ptr(), vc_ptrs.as_ptr(), n_users as i32)
                };
                qk_batched = unsafe {
                    ops_ext::rad_llm_qk_norm_rope_kv_multi(
                        s, self.q_buf.ptr as *mut f32, self.k_buf.ptr as *mut f32, self.v_buf.ptr as *const f32,
                        qn_ptr, kn_ptr, kc_arg, vc_arg,
                        offs_i.as_ptr(), lens_i.as_ptr(), caps_i.as_ptr(),
                        self.d_pos.ptr as *const i32, self.d_kv_pos.ptr as *const i32,
                        nu_arg, bs as i32, self.n_head as i32, self.n_head_kv as i32,
                        self.dh as i32, self.dh as i32, self.rope_theta, self.eps, 1, 0.0, 1,
                    ) == 0
                };
                if qk_batched {
                    gqa_batched = unsafe {
                        ops_ext::rad_llm_gqa_tree_dpos_multi(
                            s, self.q_buf.ptr as *const f32,
                            kc_arg as *const *const u16, vc_arg as *const *const u16,
                            offs_i.as_ptr(), lens_i.as_ptr(), p0_i.as_ptr(),
                            anc_ptr, self.attn_out.ptr as *mut f32, self.d_kv_pos.ptr as *const i32,
                            nu_arg, bs as i32, self.n_head as i32, self.n_head_kv as i32,
                            self.dh as i32, swa_w, 0.0, if use_dpos { 1 } else { 0 },
                        ) == 0
                    };
                }
            }
            if !qk_batched || !gqa_batched {
            for u in 0..n_users {
                let (kc, vc, cap_ctx) = self.slot_kv_ptrs(seqs[u], li);
                let u_off = u * bs;
                unsafe {
                    if !qk_batched {
                        ops_ext::rad_llm_qk_norm_rope_kv(
                            s,
                            (self.q_buf.ptr as *mut f32).add(u_off * q_dim),
                            (self.k_buf.ptr as *mut f32).add(u_off * kv_dim),
                            (self.v_buf.ptr as *const f32).add(u_off * kv_dim),
                            qn_ptr,
                            kn_ptr,
                            kc,
                            vc,
                            (self.d_pos.ptr as *const i32).add(u_off),
                            (self.d_kv_pos.ptr as *const i32).add(u_off),
                            bs as i32,
                            self.n_head as i32,
                            self.n_head_kv as i32,
                            self.dh as i32,
                            self.dh as i32,
                            cap_ctx as i32,
                            self.rope_theta,
                            self.eps,
                            1,
                            0.0,
                            1,
                        );
                    }
                    if use_dpos {
                        ops_ext::rad_llm_gqa_tree_dpos(
                            s,
                            (self.q_buf.ptr as *const f32).add(u_off * q_dim),
                            kc as *const u16,
                            vc as *const u16,
                            anc_ptr,
                            (self.attn_out.ptr as *mut f32).add(u_off * q_dim),
                            (self.d_kv_pos.ptr as *const i32).add(u_off),
                            bs as i32,
                            self.n_head as i32,
                            self.n_head_kv as i32,
                            self.dh as i32,
                            cap_ctx as i32,
                            swa_w,
                            0.0,
                        );
                    } else {
                        ops_ext::rad_llm_gqa_tree(
                            s,
                            (self.q_buf.ptr as *const f32).add(u_off * q_dim),
                            kc as *const u16,
                            vc as *const u16,
                            anc_ptr,
                            (self.attn_out.ptr as *mut f32).add(u_off * q_dim),
                            pos0s[u] as i32,
                            bs as i32,
                            self.n_head as i32,
                            self.n_head_kv as i32,
                            self.dh as i32,
                            cap_ctx as i32,
                            swa_w,
                            0.0,
                        );
                    }
                }
            }
            }
            l.wo.matmul(s, self.attn_out.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b_tot)?;
            let attn_delta = if let Some(ref cb) = l.attn_conv_base {
                unsafe {
                    ops::rad_dflash2_conv_add(s, self.proj_out.ptr as *const f32, self.dyn_buf.ptr as *const f32, cb.ptr as *const f32, self.x.ptr as *mut f32, n_embd_i, bs as i32, gs, 1, b_tot as i32);
                }
                std::ptr::null()
            } else {
                self.proj_out.ptr as *const f32
            };
            let has_mconv = l.mlp_conv_proj.is_some() && l.mlp_conv_base.is_some();
            let ffn_q8 = matches!(l.w_gate.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
            let ffn_fuse = if !has_mconv && ffn_q8 && can_fuse_q8 { 1 } else { 0 };
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(s, self.x.ptr as *mut f32, attn_delta, std::ptr::null(), l.post_attn_norm.ptr as *const f32, self.x_norm.ptr as *mut f32, self.xq_buf.ptr, n_embd_i, b_tot as i32, self.eps, 0.0, ffn_fuse);
            }
            let mlp_in_ptr = if let (Some(ref cp), Some(ref cb)) = (&l.mlp_conv_proj, &l.mlp_conv_base) {
                cp.matmul(s, self.x_norm.ptr as *const f32, self.xq_buf.ptr, self.dyn_buf.ptr as *mut f32, b_tot)?;
                unsafe {
                    ops::rad_dflash2_conv(s, self.x_norm.ptr as *const f32, self.dyn_buf.ptr as *const f32, cb.ptr as *const f32, self.x_conv.ptr as *mut f32, n_embd_i, bs as i32, gs, 0, b_tot as i32);
                    if ffn_q8 {
                        ops::rad_quantize_q8_1(s, self.x_conv.ptr as *const f32, self.xq_buf.ptr, n_embd_i, b_tot as i32);
                    }
                }
                self.x_conv.ptr as *const f32
            } else {
                if ffn_q8 && ffn_fuse == 0 {
                    unsafe { ops::rad_quantize_q8_1(s, self.x_norm.ptr as *const f32, self.xq_buf.ptr, n_embd_i, b_tot as i32); }
                }
                self.x_norm.ptr as *const f32
            };
            let mut gu_done = false;
            if b_tot >= 2 && b_tot <= max_ubt_b && matches!(l.w_gate.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && l.w_gate.fmt == l.w_up.fmt && l.w_gate.bias.is_none() && l.w_up.bias.is_none() && matches!(l.w_down.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && (self.n_ff & 31) == 0 && (l.w_gate.n_in & 31) == 0 {
                let k_arg = if l.w_gate.fmt == LinearFormat::Q8_0 { -(l.w_gate.n_in as i32) } else { l.w_gate.n_in as i32 };
                gu_done = unsafe {
                    ops_ext::rad_llm_gu_act_q4_b4(s, l.w_gate.w.ptr as *const u8, l.w_up.w.ptr as *const u8, self.xq_buf.ptr, self.act_buf.ptr, self.n_ff as i32, k_arg, b_tot as i32, 0) == 0
                };
            }
            if gu_done {
                l.w_down.matmul_prequant(s, self.act_buf.ptr, self.act_buf.ptr as *const f32, self.proj_out.ptr as *mut f32, b_tot)?;
            } else {
                l.w_gate.matmul_prequant(s, self.xq_buf.ptr, mlp_in_ptr, self.gate_buf.ptr as *mut f32, b_tot)?;
                l.w_up.matmul_prequant(s, self.xq_buf.ptr, mlp_in_ptr, self.up_buf.ptr as *mut f32, b_tot)?;
                let dn_q8 = matches!(l.w_down.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && can_act_q8;
                let wq_mode = if dn_q8 { 1 } else if cfg!(target_os = "macos") && l.w_down.fmt == LinearFormat::Q4_0 && (self.n_ff & 31) == 0 { 1 } else { 0 };
                unsafe {
                    ops_ext::rad_llm_act_mul_q8(s, self.gate_buf.ptr as *const f32, self.up_buf.ptr as *const f32, self.act_buf.ptr as *mut f32, self.xq_buf.ptr, self.n_ff as i32, b_tot as i32, 0, wq_mode);
                }
                if wq_mode != 0 {
                    l.w_down.matmul_prequant(s, self.xq_buf.ptr, self.act_buf.ptr as *const f32, self.proj_out.ptr as *mut f32, b_tot)?;
                } else {
                    l.w_down.matmul(s, self.act_buf.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b_tot)?;
                }
            }
            if let Some(ref cb) = l.mlp_conv_base {
                unsafe {
                    ops::rad_dflash2_conv_add(s, self.proj_out.ptr as *const f32, self.dyn_buf.ptr as *const f32, cb.ptr as *const f32, self.x.ptr as *mut f32, n_embd_i, bs as i32, gs, 1, b_tot as i32);
                }
                pending_delta = false;
            } else {
                pending_delta = true;
            }
        }
        let final_delta = if pending_delta { self.proj_out.ptr as *const f32 } else { std::ptr::null() };
        unsafe {
            ops_ext::rad_llm_post_res_rmsnorm_q8(s, self.x.ptr as *mut f32, final_delta, std::ptr::null(), self.output_norm.ptr as *const f32, self.h_out.ptr as *mut f32, std::ptr::null_mut(), n_embd_i, b_tot as i32, self.eps, 0.0, 0);
        }

        let h_pred_buf = self.h_pred_multi.as_ref().unwrap().ptr as *mut f32;
        let mut pred_gathered = false;
        if n_pred > 0 && (n_embd & 3) == 0 {
            let mut p_idx = Vec::with_capacity(n_pred);
            for u in 0..n_users {
                for d in 0..depth_count {
                    p_idx.push((u * bs + 1 + d) as i32);
                }
            }
            let mut ok_g = true;
            let mut off = 0usize;
            while off < n_pred {
                let take = (n_pred - off).min(64);
                let rc = unsafe {
                    ops_ext::rad_llm_cap_gather_f32(
                        s,
                        self.h_out.ptr as *const f32,
                        h_pred_buf.add(off * n_embd),
                        p_idx.as_ptr().add(off),
                        b_tot as i32,
                        n_embd as i32,
                        1,
                        take as i32,
                    )
                };
                if rc != 0 {
                    ok_g = false;
                    break;
                }
                off += take;
            }
            pred_gathered = ok_g;
        }
        if !pred_gathered {
            for u in 0..n_users {
                unsafe {
                    let src = (self.h_out.ptr as *const f32).add((u * bs + 1) * n_embd) as *const core::ffi::c_void;
                    let dst = h_pred_buf.add(u * depth_count * n_embd) as *mut core::ffi::c_void;
                    rad_hip::hipMemcpyAsync(dst, src, depth_count * n_embd * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                }
            }
        }

        let df2 = self.df2_selector.as_ref().unwrap();
        df2.hidden_proj.matmul(s, h_pred_buf as *const f32, self.xq_buf.ptr, df2.h_proj.ptr as *mut f32, n_pred)?;
        if !run_screen_select {
            return Ok(false);
        }
        let (df2_sub_mode, df2_sub_n) = match self.draft_vocab.as_ref() {
            Some(dv) => (2i32, dv.packed_len()),
            None => (0i32, 0usize),
        };
        let max_ch = 1024usize;
        let chunk_rows = (max_ch / depth_count.max(1)).max(1) * depth_count;
        let mut r_off = 0usize;
        while r_off < n_pred {
            let take = (n_pred - r_off).min(chunk_rows).min(max_ch);
            let ok = unsafe {
                target.try_lm_head_screen_topk16_sub_on(
                    s,
                    (h_pred_buf as *const f32).add(r_off * n_embd),
                    self.xq_buf.ptr,
                    take,
                    df2_sub_mode,
                    df2_sub_n,
                    (df2.d_cand_ids.ptr as *mut i32).add(r_off * 16),
                    (df2.d_cand_vals.ptr as *mut f32).add(r_off * 16),
                )
            };
            if !ok {
                return Ok(false);
            }
            r_off += take;
        }
        let eff_evict_alpha = if df2.evict_alpha > 0.0 && target.cfg.n_expert >= 128 {
            1.0 + df2.evict_alpha
        } else {
            df2.evict_alpha
        };
        let eff_softcap = if df2.softcap > 0.0 { df2.softcap } else { target.cfg.final_logit_softcap };
        unsafe {
            ops::rad_dflash2_select_path(
                s,
                df2.d_cand_ids.ptr as *const i32,
                df2.d_cand_vals.ptr as *const f32,
                df2.h_proj.ptr as *const f32,
                df2.pred_cb.ptr as *const u16,
                df2.succ_cb.ptr as *const u16,
                df2.d_draft_toks.ptr as *mut i32,
                df2.d_best_b.ptr as *mut i32,
                n_users as i32,
                bs as i32,
                self.rank as i32,
                eff_softcap,
                eff_evict_alpha,
            );
        }
        Ok(true)
    }

    pub fn draft_multi_enqueue(
        &mut self,
        seqs: &[usize],
        anchor_toks: &[i32],
        target: &mut StandardLlm,
        max_k_per_user: usize,
        done_ev: rad_hip::HipEvent,
    ) -> Result<(*const i32, usize)> {
        let n_users = seqs.len();
        if n_users == 0 || n_users != anchor_toks.len() || n_users > self.multi_cap_users {
            anyhow::bail!("invalid draft_multi n_users={n_users} cap={}", self.multi_cap_users);
        }
        if self.df2_selector.is_none() || self.h_pred_multi.is_none() {
            anyhow::bail!("draft_multi requires df2_selector and enable_multi");
        }
        let bs = max_k_per_user.clamp(2, self.block_size);
        let depth_count = bs - 1;
        let b_tot = n_users * bs;
        let n_pred = n_users * depth_count;
        let s = self.stream;

        let mut pos0s = Vec::with_capacity(n_users);
        let mut blk_toks = vec![self.mask_token_id; b_tot];
        let mut pos_ids = vec![0i32; b_tot];
        for u in 0..n_users {
            let p0 = self.slot_ctx_len(seqs[u]);
            pos0s.push(p0);
            blk_toks[u * bs] = anchor_toks[u];
            for j in 0..bs {
                pos_ids[u * bs + j] = (p0 + j) as i32;
            }
        }
        let tb = unsafe { std::slice::from_raw_parts(blk_toks.as_ptr() as *const u8, b_tot * 4) };
        let pb = unsafe { std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, b_tot * 4) };
        dev_copy_from(&mut self.d_toks, tb, Some(s))?;
        dev_copy_from(&mut self.d_pos, pb, Some(s))?;
        unsafe {
            if ops_ext::rad_llm_cap_gather_f32(s, self.d_pos.ptr as *const f32, self.d_kv_pos.ptr as *mut f32, std::ptr::null(), 1, b_tot as i32, -1, 1) != 0 {
                rad_hip::hipMemcpyAsync(self.d_kv_pos.ptr, self.d_pos.ptr, b_tot * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
            }
            if let Some(ref mut df2) = self.df2_selector {
                if ops_ext::rad_llm_cap_gather_f32(s, self.d_toks.ptr as *const f32, df2.d_draft_toks.ptr as *mut f32, std::ptr::null(), 1, b_tot as i32, -1, 1) != 0 {
                    rad_hip::hipMemcpyAsync(df2.d_draft_toks.ptr, self.d_toks.ptr, b_tot * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                }
            }
        }

        let _ = self.ensure_draft_vocab(target);
        let can_screen = target.can_screen_lm_head(1);
        let bounds_ok = (0..n_users).all(|u| pos0s[u] + bs <= self.slot_max_ctx(seqs[u]));
        let use_dev_ptrs = !cfg!(target_os = "macos")
            && unsafe { ops_ext::rad_llm_multi_dev_ptrs_supported() != 0 }
            && bounds_ok
            && n_users >= 1
            && n_users <= 16
            && self.dh <= 256;
        if use_dev_ptrs && self.d_multi_ptrs_seqs.as_slice() != seqs {
            let mut host_ptrs = vec![0u64; (self.layers.len() * 32).max(32)];
            for li in 0..self.layers.len() {
                let base = li * 32;
                for u in 0..n_users {
                    let (kc, vc, _) = self.slot_kv_ptrs(seqs[u], li);
                    host_ptrs[base + u] = kc as u64;
                    host_ptrs[base + 16 + u] = vc as u64;
                }
            }
            let raw = unsafe { std::slice::from_raw_parts(host_ptrs.as_ptr() as *const u8, host_ptrs.len() * 8) };
            dev_copy_from(&mut self.d_multi_ptrs, raw, Some(s))?;
            self.d_multi_ptrs_seqs.clear();
            self.d_multi_ptrs_seqs.extend_from_slice(seqs);
        }
        let is_contig = seqs.iter().enumerate().all(|(i, &sq)| sq == i);
        let is_c4_sub = (seqs.len() == 3 && seqs.last().copied().unwrap_or(99) < 4)
            || (seqs.len() == 2 && seqs.windows(2).all(|w| w[1] == w[0] + 1) && seqs[0] + 2 <= 4);
        let is_c8_sub7 = seqs.len() == 7 && seqs.last().copied().unwrap_or(99) < 8;
        let can_graph = !cfg!(target_os = "macos")
            && can_screen
            && (use_dev_ptrs || is_contig || is_c4_sub || is_c8_sub7)
            && std::env::var("RAD_MULTI_GRAPH").map(|v| v != "0").unwrap_or(true)
            && std::env::var("RAD_NO_GRAPH").map(|v| v != "1").unwrap_or(true);
        let graph_seqs: Vec<usize> = if use_dev_ptrs { vec![n_users] } else { seqs.to_vec() };
        let gkey = (graph_seqs.clone(), bs, target.tok_embd_ptr());
        let mut ran_full = false;
        let mut ran_body = false;

        if can_graph {
            let have_g = self.multi_draft_graphs.iter().any(|(gs, gb, gt, _)| *gs == graph_seqs && *gb == bs && *gt == gkey.2);
            let failed_g = self.multi_draft_failed.iter().any(|k| *k == gkey);
            let warmed_g = self.multi_draft_warmed.iter().any(|k| *k == gkey);
            if !have_g && !failed_g {
                if !warmed_g {
                    self.multi_draft_warmed.push(gkey.clone());
                    let sc = self.enqueue_draft_multi_body(s, seqs, &pos0s, bs, target, true, true, use_dev_ptrs)?;
                    ran_body = true;
                    ran_full = sc;
                } else {
                    unsafe { rad_hip::hipStreamSynchronize(s) };
                    let mut cap_ok = false;
                    let cap = unsafe {
                        rad_hip::CapturedGraph::capture(|gs| {
                            if let Ok(true) = self.enqueue_draft_multi_body(gs, seqs, &pos0s, bs, target, true, true, use_dev_ptrs) {
                                cap_ok = true;
                            }
                        })
                    };
                    if let (true, Ok(g)) = (cap_ok, cap) {
                        if self.multi_draft_graphs.len() >= 48 {
                            self.multi_draft_graphs.remove(0);
                        }
                        self.multi_draft_graphs.push((graph_seqs.clone(), bs, gkey.2, g));
                    } else {
                        self.multi_draft_failed.push(gkey.clone());
                    }
                }
            }
            if !ran_body {
                if let Some((_, _, _, ref g)) = self.multi_draft_graphs.iter().find(|(gs, gb, gt, _)| *gs == graph_seqs && *gb == bs && *gt == gkey.2) {
                    g.launch_on(s).map_err(rad_hip::HipFail)?;
                    ran_body = true;
                    ran_full = true;
                }
            }
        }

        if !ran_body {
            ran_full = self.enqueue_draft_multi_body(s, seqs, &pos0s, bs, target, false, can_screen, use_dev_ptrs)?;
        }

        if !ran_full {
            let h_pred_buf = self.h_pred_multi.as_ref().unwrap().ptr as *mut f32;
            let df2 = self.df2_selector.as_mut().unwrap();
            unsafe { rad_hip::hipStreamSynchronize(s) };
            let (u64_v, c64_i) = target.lm_head_topk64_dev(h_pred_buf as *const f32, n_pred)?;
            let mut cids16 = vec![0i32; n_pred * 16];
            let mut cvals16 = vec![0.0f32; n_pred * 16];
            for d in 0..n_pred {
                cids16[d * 16..(d + 1) * 16].copy_from_slice(&c64_i[d * 64..d * 64 + 16]);
                cvals16[d * 16..(d + 1) * 16].copy_from_slice(&u64_v[d * 64..d * 64 + 16]);
            }
            let ib = unsafe { std::slice::from_raw_parts(cids16.as_ptr() as *const u8, cids16.len() * 4) };
            let vb = unsafe { std::slice::from_raw_parts(cvals16.as_ptr() as *const u8, cvals16.len() * 4) };
            dev_copy_from(&mut df2.d_cand_ids, ib, Some(s))?;
            dev_copy_from(&mut df2.d_cand_vals, vb, Some(s))?;
            let eff_evict_alpha = if df2.evict_alpha > 0.0 && target.cfg.n_expert >= 128 {
                1.0 + df2.evict_alpha
            } else {
                df2.evict_alpha
            };
            unsafe {
                ops::rad_dflash2_select_path(
                    s,
                    df2.d_cand_ids.ptr as *const i32,
                    df2.d_cand_vals.ptr as *const f32,
                    df2.h_proj.ptr as *const f32,
                    df2.pred_cb.ptr as *const u16,
                    df2.succ_cb.ptr as *const u16,
                    df2.d_draft_toks.ptr as *mut i32,
                    df2.d_best_b.ptr as *mut i32,
                    n_users as i32,
                    bs as i32,
                    self.rank as i32,
                    df2.softcap,
                    eff_evict_alpha,
                );
            }
        }
        if !done_ev.is_null() {
            unsafe { let _ = rad_hip::hipEventRecord(done_ev, s); }
        }
        let df2 = self.df2_selector.as_ref().unwrap();
        Ok((df2.d_draft_toks.ptr as *const i32, bs))
    }

    fn enqueue_draft_multi_body_packed(
        &self,
        s: HipStream,
        n_users: usize,
        b_tot: usize,
        n_pred: usize,
        max_ku_cap: usize,
        target: &StandardLlm,
    ) -> Result<bool> {
        let n_embd = self.n_embd;
        let n_embd_i = n_embd as i32;
        let d_mp_base = self.d_multi_ptrs.ptr as *const u64;
        let d_meta = self.d_pk_meta.ptr as *const i32;
        let (d_pk_toks, d_pk_pos, d_u_off, d_u_len, d_p_off, d_p_idx, d_anchor) = unsafe {
            (
                d_meta,
                d_meta.add(128),
                d_meta.add(256),
                d_meta.add(272),
                d_meta.add(288),
                d_meta.add(304),
                d_meta.add(432),
            )
        };
        let caps_i = vec![self.max_ctx as i32; n_users];
        let nu_arg = -(n_users as i32) - 1000;

        target.embed_tokens_into_dev_on(s, d_pk_toks, self.x.ptr as *mut f32, b_tot)?;
        let can_fuse_q8 = !cfg!(target_os = "macos") && n_embd <= 8192 && (n_embd & 31) == 0;
        let can_act_q8 = !cfg!(target_os = "macos") && (self.n_ff & 31) == 0;
        let anc_ptr = if self.is_causal { self.d_causal_anc.ptr as *const u64 } else { std::ptr::null() };
        let gs = self.conv_group_size as i32;
        let mut pending_delta = false;

        for (li, l) in self.layers.iter().enumerate() {
            let has_aconv = l.attn_conv_proj.is_some() && l.attn_conv_base.is_some();
            let aconv_q8 = l.attn_conv_proj.as_ref().map(|cp| matches!(cp.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)).unwrap_or(false);
            let attn_q8 = matches!(l.wq.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
            let attn_fuse = if ((has_aconv && aconv_q8) || (!has_aconv && attn_q8)) && can_fuse_q8 { 1 } else { 0 };
            let delta_in = if pending_delta { self.proj_out.ptr as *const f32 } else { std::ptr::null() };
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(s, self.x.ptr as *mut f32, delta_in, std::ptr::null(), l.input_norm.ptr as *const f32, self.x_norm.ptr as *mut f32, self.xq_buf.ptr, n_embd_i, b_tot as i32, self.eps, 0.0, attn_fuse);
            }
            let attn_in_ptr = if let (Some(ref cp), Some(ref cb)) = (&l.attn_conv_proj, &l.attn_conv_base) {
                if attn_fuse != 0 {
                    cp.matmul_prequant(s, self.xq_buf.ptr, self.x_norm.ptr as *const f32, self.dyn_buf.ptr as *mut f32, b_tot)?;
                } else {
                    cp.matmul(s, self.x_norm.ptr as *const f32, self.xq_buf.ptr, self.dyn_buf.ptr as *mut f32, b_tot)?;
                }
                if attn_q8 && (n_embd & 31) == 0 {
                    unsafe {
                        ops::rad_dflash2_conv_packed_q8(s, self.x_norm.ptr as *const f32, self.dyn_buf.ptr as *const f32, cb.ptr as *const f32, d_anchor, self.xq_buf.ptr, n_embd_i, gs, 0, b_tot as i32);
                    }
                } else {
                    unsafe {
                        ops::rad_dflash2_conv_packed(s, self.x_norm.ptr as *const f32, self.dyn_buf.ptr as *const f32, cb.ptr as *const f32, d_anchor, self.x_conv.ptr as *mut f32, n_embd_i, gs, 0, b_tot as i32);
                        if attn_q8 {
                            ops::rad_quantize_q8_1(s, self.x_conv.ptr as *const f32, self.xq_buf.ptr, n_embd_i, b_tot as i32);
                        }
                    }
                }
                self.x_conv.ptr as *const f32
            } else {
                if attn_q8 && attn_fuse == 0 {
                    unsafe { ops::rad_quantize_q8_1(s, self.x_norm.ptr as *const f32, self.xq_buf.ptr, n_embd_i, b_tot as i32); }
                }
                self.x_norm.ptr as *const f32
            };
            let max_ubt_b = if cfg!(target_os = "macos") { 1024 } else { 128 };
            let mut qkv_done = false;
            if b_tot >= 2 && b_tot <= max_ubt_b && matches!(l.wq.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && l.wq.fmt == l.wk.fmt && l.wq.fmt == l.wv.fmt && l.wq.bias.is_none() && l.wk.bias.is_none() && l.wv.bias.is_none() {
                let k_arg = if l.wq.fmt == LinearFormat::Q8_0 { -(l.wq.n_in as i32) } else { l.wq.n_in as i32 };
                qkv_done = unsafe {
                    ops_ext::rad_llm_qkv_q4_b4(s, l.wq.w.ptr as *const u8, l.wk.w.ptr as *const u8, l.wv.w.ptr as *const u8, self.xq_buf.ptr, self.q_buf.ptr as *mut f32, self.k_buf.ptr as *mut f32, self.v_buf.ptr as *mut f32, l.wq.n_out as i32, l.wk.n_out as i32, k_arg, b_tot as i32) == 0
                };
            }
            if !qkv_done {
                l.wq.matmul_prequant(s, self.xq_buf.ptr, attn_in_ptr, self.q_buf.ptr as *mut f32, b_tot)?;
                l.wk.matmul_prequant(s, self.xq_buf.ptr, attn_in_ptr, self.k_buf.ptr as *mut f32, b_tot)?;
                l.wv.matmul_prequant(s, self.xq_buf.ptr, attn_in_ptr, self.v_buf.ptr as *mut f32, b_tot)?;
            }
            let qn_ptr = l.q_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
            let kn_ptr = l.k_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
            let swa_w = self.swa_windows.get(li).copied().unwrap_or(0);
            let (kc_arg, vc_arg) = unsafe {
                (
                    d_mp_base.add(li * 32) as *const *mut u16,
                    d_mp_base.add(li * 32 + 16) as *const *mut u16,
                )
            };
            let qk_ok = unsafe {
                ops_ext::rad_llm_qk_norm_rope_kv_multi(
                    s, self.q_buf.ptr as *mut f32, self.k_buf.ptr as *mut f32, self.v_buf.ptr as *const f32,
                    qn_ptr, kn_ptr, kc_arg, vc_arg,
                    d_u_off, d_u_len, caps_i.as_ptr(),
                    d_pk_pos, d_pk_pos,
                    nu_arg, max_ku_cap as i32, self.n_head as i32, self.n_head_kv as i32,
                    self.dh as i32, self.dh as i32, self.rope_theta, self.eps, 1, 0.0, 1,
                ) == 0
            };
            if !qk_ok { return Ok(false); }
            let mut gqa_q8_ok = false;
            if !cfg!(target_os = "macos")
                && self.dh == 128
                && matches!(l.wo.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                && self.n_head * self.dh == l.wo.n_in
            {
                gqa_q8_ok = unsafe {
                    ops_ext::rad_llm_gqa_tree_dpos_multi(
                        s, self.q_buf.ptr as *const f32,
                        kc_arg as *const *const u16, vc_arg as *const *const u16,
                        d_u_off, d_u_len, std::ptr::null(),
                        anc_ptr, self.xq_buf.ptr as *mut f32, d_pk_pos,
                        nu_arg, max_ku_cap as i32, self.n_head as i32, self.n_head_kv as i32,
                        -(self.dh as i32), swa_w, 0.0, 1,
                    ) == 0
                };
            }
            if gqa_q8_ok {
                l.wo.matmul_prequant(s, self.xq_buf.ptr, self.attn_out.ptr as *const f32, self.proj_out.ptr as *mut f32, b_tot)?;
            } else {
                let gqa_ok = unsafe {
                    ops_ext::rad_llm_gqa_tree_dpos_multi(
                        s, self.q_buf.ptr as *const f32,
                        kc_arg as *const *const u16, vc_arg as *const *const u16,
                        d_u_off, d_u_len, std::ptr::null(),
                        anc_ptr, self.attn_out.ptr as *mut f32, d_pk_pos,
                        nu_arg, max_ku_cap as i32, self.n_head as i32, self.n_head_kv as i32,
                        self.dh as i32, swa_w, 0.0, 1,
                    ) == 0
                };
                if !gqa_ok { return Ok(false); }
                l.wo.matmul(s, self.attn_out.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b_tot)?;
            }
            let attn_delta = if let Some(ref cb) = l.attn_conv_base {
                unsafe {
                    ops::rad_dflash2_conv_add_packed(s, self.proj_out.ptr as *const f32, self.dyn_buf.ptr as *const f32, cb.ptr as *const f32, d_anchor, self.x.ptr as *mut f32, n_embd_i, gs, 1, b_tot as i32);
                }
                std::ptr::null()
            } else {
                self.proj_out.ptr as *const f32
            };
            let has_mconv = l.mlp_conv_proj.is_some() && l.mlp_conv_base.is_some();
            let mconv_q8 = l.mlp_conv_proj.as_ref().map(|cp| matches!(cp.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)).unwrap_or(false);
            let ffn_q8 = matches!(l.w_gate.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
            let ffn_fuse = if ((has_mconv && mconv_q8) || (!has_mconv && ffn_q8)) && can_fuse_q8 { 1 } else { 0 };
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(s, self.x.ptr as *mut f32, attn_delta, std::ptr::null(), l.post_attn_norm.ptr as *const f32, self.x_norm.ptr as *mut f32, self.xq_buf.ptr, n_embd_i, b_tot as i32, self.eps, 0.0, ffn_fuse);
            }
            let mlp_in_ptr = if let (Some(ref cp), Some(ref cb)) = (&l.mlp_conv_proj, &l.mlp_conv_base) {
                if ffn_fuse != 0 {
                    cp.matmul_prequant(s, self.xq_buf.ptr, self.x_norm.ptr as *const f32, self.dyn_buf.ptr as *mut f32, b_tot)?;
                } else {
                    cp.matmul(s, self.x_norm.ptr as *const f32, self.xq_buf.ptr, self.dyn_buf.ptr as *mut f32, b_tot)?;
                }
                if ffn_q8 && (n_embd & 31) == 0 {
                    unsafe {
                        ops::rad_dflash2_conv_packed_q8(s, self.x_norm.ptr as *const f32, self.dyn_buf.ptr as *const f32, cb.ptr as *const f32, d_anchor, self.xq_buf.ptr, n_embd_i, gs, 0, b_tot as i32);
                    }
                } else {
                    unsafe {
                        ops::rad_dflash2_conv_packed(s, self.x_norm.ptr as *const f32, self.dyn_buf.ptr as *const f32, cb.ptr as *const f32, d_anchor, self.x_conv.ptr as *mut f32, n_embd_i, gs, 0, b_tot as i32);
                        if ffn_q8 {
                            ops::rad_quantize_q8_1(s, self.x_conv.ptr as *const f32, self.xq_buf.ptr, n_embd_i, b_tot as i32);
                        }
                    }
                }
                self.x_conv.ptr as *const f32
            } else {
                if ffn_q8 && ffn_fuse == 0 {
                    unsafe { ops::rad_quantize_q8_1(s, self.x_norm.ptr as *const f32, self.xq_buf.ptr, n_embd_i, b_tot as i32); }
                }
                self.x_norm.ptr as *const f32
            };
            let mut gu_done = false;
            if b_tot >= 2 && b_tot <= max_ubt_b && matches!(l.w_gate.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && l.w_gate.fmt == l.w_up.fmt && l.w_gate.bias.is_none() && l.w_up.bias.is_none() && matches!(l.w_down.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && (self.n_ff & 31) == 0 && (l.w_gate.n_in & 31) == 0 {
                let k_arg = if l.w_gate.fmt == LinearFormat::Q8_0 { -(l.w_gate.n_in as i32) } else { l.w_gate.n_in as i32 };
                gu_done = unsafe {
                    ops_ext::rad_llm_gu_act_q4_b4(s, l.w_gate.w.ptr as *const u8, l.w_up.w.ptr as *const u8, self.xq_buf.ptr, self.act_buf.ptr, self.n_ff as i32, k_arg, b_tot as i32, 0) == 0
                };
            }
            if gu_done {
                l.w_down.matmul_prequant(s, self.act_buf.ptr, self.act_buf.ptr as *const f32, self.proj_out.ptr as *mut f32, b_tot)?;
            } else {
                l.w_gate.matmul_prequant(s, self.xq_buf.ptr, mlp_in_ptr, self.gate_buf.ptr as *mut f32, b_tot)?;
                l.w_up.matmul_prequant(s, self.xq_buf.ptr, mlp_in_ptr, self.up_buf.ptr as *mut f32, b_tot)?;
                let dn_q8 = matches!(l.w_down.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && can_act_q8;
                let wq_mode = if dn_q8 { 1 } else { 0 };
                unsafe {
                    ops_ext::rad_llm_act_mul_q8(s, self.gate_buf.ptr as *const f32, self.up_buf.ptr as *const f32, self.act_buf.ptr as *mut f32, self.xq_buf.ptr, self.n_ff as i32, b_tot as i32, 0, wq_mode);
                }
                if wq_mode != 0 {
                    l.w_down.matmul_prequant(s, self.xq_buf.ptr, self.act_buf.ptr as *const f32, self.proj_out.ptr as *mut f32, b_tot)?;
                } else {
                    l.w_down.matmul(s, self.act_buf.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b_tot)?;
                }
            }
            if let Some(ref cb) = l.mlp_conv_base {
                unsafe {
                    ops::rad_dflash2_conv_add_packed(s, self.proj_out.ptr as *const f32, self.dyn_buf.ptr as *const f32, cb.ptr as *const f32, d_anchor, self.x.ptr as *mut f32, n_embd_i, gs, 1, b_tot as i32);
                }
                pending_delta = false;
            } else {
                pending_delta = true;
            }
        }
        let final_delta = if pending_delta { self.proj_out.ptr as *const f32 } else { std::ptr::null() };
        unsafe {
            ops_ext::rad_llm_post_res_rmsnorm_q8(s, self.x.ptr as *mut f32, final_delta, std::ptr::null(), self.output_norm.ptr as *const f32, self.h_out.ptr as *mut f32, std::ptr::null_mut(), n_embd_i, b_tot as i32, self.eps, 0.0, 0);
        }
        if n_pred == 0 {
            return Ok(true);
        }
        let h_pred_buf = self.h_pred_multi.as_ref().unwrap().ptr as *mut f32;
        if unsafe { ops::rad_dflash2_gather_pred_f32(s, self.h_out.ptr as *const f32, h_pred_buf, d_p_idx, n_embd_i, n_pred as i32) } != 0 {
            return Ok(false);
        }
        let df2 = self.df2_selector.as_ref().unwrap();
        df2.hidden_proj.matmul(s, h_pred_buf as *const f32, self.xq_buf.ptr, df2.h_proj.ptr as *mut f32, n_pred)?;
        let (df2_sub_mode, df2_sub_n) = match self.draft_vocab.as_ref() {
            Some(dv) => (2i32, dv.packed_len()),
            None => (0i32, 0usize),
        };
        let hp_preq = !cfg!(target_os = "macos") && matches!(df2.hidden_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
        let ok = if hp_preq {
            target.try_lm_head_screen_topk16_sub_prequant_on(
                s,
                h_pred_buf as *const f32,
                self.xq_buf.ptr as *const core::ffi::c_void,
                n_pred,
                df2_sub_mode,
                df2_sub_n,
                df2.d_cand_ids.ptr as *mut i32,
                df2.d_cand_vals.ptr as *mut f32,
            )
        } else {
            target.try_lm_head_screen_topk16_sub_on(
                s,
                h_pred_buf as *const f32,
                self.xq_buf.ptr,
                n_pred,
                df2_sub_mode,
                df2_sub_n,
                df2.d_cand_ids.ptr as *mut i32,
                df2.d_cand_vals.ptr as *mut f32,
            )
        };
        if !ok {
            return Ok(false);
        }
        unsafe {
            ops::rad_dflash2_select_path_packed(
                s,
                df2.d_cand_ids.ptr as *const i32,
                df2.d_cand_vals.ptr as *const f32,
                df2.h_proj.ptr as *const f32,
                df2.pred_cb.ptr as *const u16,
                df2.succ_cb.ptr as *const u16,
                d_u_off,
                d_u_len,
                d_p_off,
                df2.d_draft_toks.ptr as *mut i32,
                n_users as i32,
                self.rank as i32,
                df2.softcap,
            );
        }
        Ok(true)
    }

    pub fn draft_multi_enqueue_packed(
        &mut self,
        seqs: &[usize],
        anchor_toks: &[i32],
        k_vec: &[usize],
        target: &mut StandardLlm,
        done_ev: rad_hip::HipEvent,
    ) -> Result<Option<*const i32>> {
        let n_users = seqs.len();
        if cfg!(target_os = "macos")
            || n_users == 0
            || n_users > 16
            || n_users != anchor_toks.len()
            || n_users != k_vec.len()
            || n_users > self.multi_cap_users
            || self.df2_selector.is_none()
            || self.h_pred_multi.is_none()
            || self.dh > 256
            || (self.n_embd & 3) != 0
            || unsafe { ops_ext::rad_llm_multi_dev_ptrs_supported() == 0 }
        {
            return Ok(None);
        }
        let max_ku_lim = self.block_size.min(16);
        let b_tot: usize = k_vec.iter().sum();
        let max_ku_req = k_vec.iter().copied().max().unwrap_or(1);
        if b_tot == 0 || b_tot > 128 || k_vec.iter().any(|&ku| ku == 0 || ku > max_ku_lim) {
            return Ok(None);
        }
        let max_ku_cap = if max_ku_req <= 5 { 5 } else if max_ku_req <= 6 { 6 } else if max_ku_req <= 8 { 8 } else { max_ku_lim }.min(max_ku_lim);
        let n_pred = b_tot - n_users;
        if n_pred > 128 {
            return Ok(None);
        }
        let _ = self.ensure_draft_vocab(target);
        if !target.can_screen_lm_head(n_pred.max(1)) {
            return Ok(None);
        }
        let mut meta = [0i32; 560];
        let mut cur_u = 0usize;
        let mut cur_p = 0usize;
        for j in 0..b_tot {
            meta[j] = self.mask_token_id;
        }
        for u in 0..n_users {
            let ku = k_vec[u];
            let p0 = self.slot_ctx_len(seqs[u]);
            if p0 + ku > self.slot_max_ctx(seqs[u]) {
                return Ok(None);
            }
            meta[256 + u] = cur_u as i32;
            meta[272 + u] = ku as i32;
            meta[288 + u] = cur_p as i32;
            meta[432 + cur_u] = 1;
            meta[cur_u] = anchor_toks[u];
            for j in 0..ku {
                meta[128 + cur_u + j] = (p0 + j) as i32;
                if j > 0 {
                    meta[304 + cur_p + j - 1] = (cur_u + j) as i32;
                }
            }
            cur_u += ku;
            cur_p += ku - 1;
        }
        let s = self.stream;
        let meta_len = 432 + b_tot;
        let used_pin_pk = if let Some(ref pin) = self.h_pin_meta {
            if pin.len >= 512 + meta_len * 4 {
                unsafe {
                    let dst_h = (pin.ptr as *mut u8).add(512);
                    std::ptr::copy_nonoverlapping(meta.as_ptr() as *const u8, dst_h, meta_len * 4);
                    let rc = rad_hip::hipMemcpyAsync(self.d_pk_meta.ptr, dst_h as *const core::ffi::c_void, meta_len * 4, rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, s);
                    rc == rad_hip::HIP_SUCCESS
                }
            } else {
                false
            }
        } else {
            false
        };
        if !used_pin_pk {
            let mb = unsafe { std::slice::from_raw_parts(meta.as_ptr() as *const u8, meta_len * 4) };
            dev_copy_from(&mut self.d_pk_meta, mb, Some(s))?;
        }
        unsafe {
            if let Some(ref mut df2) = self.df2_selector {
                if ops_ext::rad_llm_cap_gather_f32(s, self.d_pk_meta.ptr as *const f32, df2.d_draft_toks.ptr as *mut f32, std::ptr::null(), 1, b_tot as i32, -1, 1) != 0 {
                    rad_hip::hipMemcpyAsync(df2.d_draft_toks.ptr, self.d_pk_meta.ptr, b_tot * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                }
            }
        }
        if self.d_multi_ptrs_seqs.as_slice() != seqs {
            let mut host_ptrs = vec![0u64; (self.layers.len() * 32).max(32)];
            for li in 0..self.layers.len() {
                let base = li * 32;
                for u in 0..n_users {
                    let (kc, vc, _) = self.slot_kv_ptrs(seqs[u], li);
                    host_ptrs[base + u] = kc as u64;
                    host_ptrs[base + 16 + u] = vc as u64;
                }
            }
            let raw = unsafe { std::slice::from_raw_parts(host_ptrs.as_ptr() as *const u8, host_ptrs.len() * 8) };
            dev_copy_from(&mut self.d_multi_ptrs, raw, Some(s))?;
            self.d_multi_ptrs_seqs.clear();
            self.d_multi_ptrs_seqs.extend_from_slice(seqs);
        }
        let can_graph = std::env::var("RAD_MULTI_GRAPH").map(|v| v != "0").unwrap_or(true)
            && std::env::var("RAD_NO_GRAPH").map(|v| v != "1").unwrap_or(true);
        let bt_key = b_tot * 32 + max_ku_cap;
        let gkey = (n_users, bt_key, target.tok_embd_ptr());
        let mut ran = false;
        if can_graph {
            let have_g = self.multi_packed_graphs.iter().any(|(nu, bt, gt, _)| *nu == gkey.0 && *bt == gkey.1 && *gt == gkey.2);
            let failed_g = self.multi_packed_failed.iter().any(|k| *k == gkey);
            let warmed_g = self.multi_packed_warmed.iter().any(|k| *k == gkey);
            if !have_g && !failed_g {
                if !warmed_g {
                    self.multi_packed_warmed.push(gkey);
                    if !self.enqueue_draft_multi_body_packed(s, n_users, b_tot, n_pred, max_ku_cap, target)? {
                        return Ok(None);
                    }
                    ran = true;
                } else {
                    unsafe { rad_hip::hipStreamSynchronize(s) };
                    let mut cap_ok = false;
                    let cap = unsafe {
                        rad_hip::CapturedGraph::capture(|gs| {
                            if let Ok(true) = self.enqueue_draft_multi_body_packed(gs, n_users, b_tot, n_pred, max_ku_cap, target) {
                                cap_ok = true;
                            }
                        })
                    };
                    if let (true, Ok(g)) = (cap_ok, cap) {
                        if self.multi_packed_graphs.len() >= 32 {
                            self.multi_packed_graphs.remove(0);
                        }
                        self.multi_packed_graphs.push((gkey.0, gkey.1, gkey.2, g));
                    } else {
                        self.multi_packed_failed.push(gkey);
                    }
                }
            }
            if !ran {
                if let Some((_, _, _, ref g)) = self.multi_packed_graphs.iter().find(|(nu, bt, gt, _)| *nu == gkey.0 && *bt == gkey.1 && *gt == gkey.2) {
                    g.launch_on(s).map_err(rad_hip::HipFail)?;
                    ran = true;
                }
            }
        }
        if !ran {
            if !self.enqueue_draft_multi_body_packed(s, n_users, b_tot, n_pred, max_ku_cap, target)? {
                return Ok(None);
            }
        }
        if !done_ev.is_null() {
            unsafe { let _ = rad_hip::hipEventRecord(done_ev, s); }
        }
        let df2 = self.df2_selector.as_ref().unwrap();
        Ok(Some(df2.d_draft_toks.ptr as *const i32))
    }

    pub fn patch_draft_toks_slices(&self, patches: &[(usize, Vec<i32>)]) {
        if patches.is_empty() {
            return;
        }
        if let Some(ref df2) = self.df2_selector {
            let s = self.stream;
            for (off, toks) in patches {
                if !toks.is_empty() {
                    unsafe {
                        rad_hip::hipMemcpyAsync(
                            (df2.d_draft_toks.ptr as *mut i32).add(*off) as *mut core::ffi::c_void,
                            toks.as_ptr() as *const core::ffi::c_void,
                            toks.len() * 4,
                            rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                            s,
                        );
                    }
                }
            }
        }
    }

    pub fn draft_multi_packed(
        &mut self,
        seqs: &[usize],
        anchor_toks: &[i32],
        k_vec: &[usize],
        target: &mut StandardLlm,
    ) -> Result<Option<Vec<Vec<i32>>>> {
        let pt = match self.draft_multi_enqueue_packed(seqs, anchor_toks, k_vec, target, std::ptr::null_mut())? {
            Some(p) => p,
            None => return Ok(None),
        };
        let b_tot: usize = k_vec.iter().sum();
        unsafe { rad_hip::hipStreamSynchronize(self.stream); }
        let mut all_toks = vec![0i32; b_tot];
        unsafe {
            rad_hip::hipMemcpy(
                all_toks.as_mut_ptr() as *mut core::ffi::c_void,
                pt as *const core::ffi::c_void,
                b_tot * 4,
                rad_hip::HIP_MEMCPY_DEVICE_TO_HOST,
            );
        }
        let mut out = Vec::with_capacity(seqs.len());
        let mut off = 0usize;
        for &ku in k_vec {
            out.push(all_toks[off..off + ku].to_vec());
            off += ku;
        }
        Ok(Some(out))
    }

    pub fn draft_multi(
        &mut self,
        seqs: &[usize],
        anchor_toks: &[i32],
        target: &mut StandardLlm,
        max_k_per_user: usize,
    ) -> Result<Vec<Vec<i32>>> {
        let (_, bs) = self.draft_multi_enqueue(seqs, anchor_toks, target, max_k_per_user, std::ptr::null_mut())?;
        let n_users = seqs.len();
        let b_tot = n_users * bs;
        unsafe { rad_hip::hipStreamSynchronize(self.stream); }
        let df2 = self.df2_selector.as_ref().unwrap();
        let cap_k = max_k_per_user.clamp(2, bs);
        let mut all_toks = vec![0i32; b_tot];
        dev_copy_to_host(&df2.d_draft_toks, unsafe { std::slice::from_raw_parts_mut(all_toks.as_mut_ptr() as *mut u8, b_tot * 4) })?;
        let mut out = Vec::with_capacity(n_users);
        if n_users >= 2 {
            for u in 0..n_users {
                out.push(all_toks[u * bs..u * bs + cap_k].to_vec());
            }
        } else {
            let mut best_bs = vec![bs as i32; n_users];
            dev_copy_to_host(&df2.d_best_b, unsafe { std::slice::from_raw_parts_mut(best_bs.as_mut_ptr() as *mut u8, n_users * 4) })?;
            let k = (best_bs[0] as usize).clamp(2, cap_k);
            out.push(all_toks[..k].to_vec());
        }
        Ok(out)
    }

    fn enqueue_inj_multi_body(
        &self,
        s: HipStream,
        n_users: usize,
        b_pad: usize,
        max_ku_cap: usize,
        cap_max: i32,
    ) -> Result<bool> {
        let n_embd_i = self.n_embd as i32;
        self.fc.matmul(s, self.inj_feats.ptr as *const f32, self.xq_buf.ptr, self.inj_proj.ptr as *mut f32, b_pad)?;
        let inj_q8 = matches!(self.layers[0].wk.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
        let inj_fuse_q8 = if inj_q8 && !cfg!(target_os = "macos") && self.n_embd <= 8192 && (self.n_embd & 31) == 0 { 1 } else { 0 };
        unsafe {
            ops_ext::rad_llm_post_res_rmsnorm_q8(s, self.inj_proj.ptr as *mut f32, std::ptr::null(), std::ptr::null(), self.hidden_norm.ptr as *const f32, self.inj_norm.ptr as *mut f32, self.xq_buf.ptr, n_embd_i, b_pad as i32, self.eps, 0.0, inj_fuse_q8);
            if inj_q8 && inj_fuse_q8 == 0 {
                ops::rad_quantize_q8_1(s, self.inj_norm.ptr as *const f32, self.xq_buf.ptr, n_embd_i, b_pad as i32);
            }
        }
        let d_pos = self.d_inj_meta.ptr as *const i32;
        let d_off = unsafe { (self.d_inj_meta.ptr as *const i32).add(64) };
        let d_len = unsafe { (self.d_inj_meta.ptr as *const i32).add(80) };
        let caps_i = [cap_max; 16];
        let nu_arg = -(1000 + n_users as i32);
        for (li, l) in self.layers.iter().enumerate() {
            let mut kv_pair_done = false;
            if matches!(l.wk.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                && l.wk.fmt == l.wv.fmt
                && l.wk.bias.is_none()
                && l.wv.bias.is_none()
            {
                let k_arg = if l.wk.fmt == LinearFormat::Q8_0 { -(l.wk.n_in as i32) } else { l.wk.n_in as i32 };
                kv_pair_done = unsafe {
                    ops_ext::rad_llm_pair_q4_b14(
                        s,
                        l.wk.w.ptr as *const u8,
                        l.wv.w.ptr as *const u8,
                        self.xq_buf.ptr,
                        self.inj_k.ptr as *mut f32,
                        self.inj_v.ptr as *mut f32,
                        l.wk.n_out as i32,
                        l.wv.n_out as i32,
                        k_arg,
                        b_pad as i32,
                    ) == 0
                };
            }
            if !kv_pair_done {
                l.wk.matmul_prequant(s, self.xq_buf.ptr, self.inj_norm.ptr as *const f32, self.inj_k.ptr as *mut f32, b_pad)?;
                l.wv.matmul_prequant(s, self.xq_buf.ptr, self.inj_norm.ptr as *const f32, self.inj_v.ptr as *mut f32, b_pad)?;
            }
            let qn_ptr = l.q_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
            let kn_ptr = l.k_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
            let d_kc = unsafe { (self.d_multi_ptrs.ptr as *const u64).add(li * 32) as *const *mut u16 };
            let d_vc = unsafe { (self.d_multi_ptrs.ptr as *const u64).add(li * 32 + 16) as *const *mut u16 };
            let rc = unsafe {
                ops_ext::rad_llm_qk_norm_rope_kv_multi(
                    s, self.inj_q_dummy.ptr as *mut f32, self.inj_k.ptr as *mut f32, self.inj_v.ptr as *const f32,
                    qn_ptr, kn_ptr, d_kc, d_vc,
                    d_off, d_len, caps_i.as_ptr(),
                    d_pos, d_pos,
                    nu_arg, max_ku_cap as i32, 0, self.n_head_kv as i32,
                    self.dh as i32, self.dh as i32, self.rope_theta, self.eps, 1, 0.0, 1,
                )
            };
            if rc != 0 {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub fn inject_accepted_multi_dev(
        &mut self,
        target: &StandardLlm,
        seqs: &[usize],
        offsets: &[usize],
        acc_lens: &[usize],
        pos0s: &[usize],
    ) -> Result<()> {
        let n_users = seqs.len();
        let tot_acc: usize = acc_lens.iter().sum();
        if n_users == 0 || tot_acc == 0 {
            return Ok(());
        }
        let s = self.stream;
        let n_embd_i = self.n_embd as i32;
        let n_cap = self.target_layer_ids.len();
        let kv_dim = self.n_head_kv * self.dh;
        let mut flat_nodes = Vec::with_capacity(tot_acc);
        let mut flat_pos = Vec::with_capacity(tot_acc);
        let mut max_acc_u = 0usize;
        let mut max_cap_ctx = 0usize;
        for u in 0..n_users {
            let cap_ctx = self.slot_max_ctx(seqs[u]);
            if cap_ctx > max_cap_ctx { max_cap_ctx = cap_ctx; }
            if acc_lens[u] > max_acc_u { max_acc_u = acc_lens[u]; }
            if pos0s[u] + acc_lens[u] > cap_ctx {
                anyhow::bail!("ubtree multi context overflow seq={} {} + {} > {}", seqs[u], pos0s[u], acc_lens[u], cap_ctx);
            }
            for j in 0..acc_lens[u] {
                flat_nodes.push((offsets[u] + j) as i32);
                flat_pos.push((pos0s[u] + j) as i32);
            }
        }
        target.gather_tree_cap_feats_to_dev(&flat_nodes, self.inj_feats.ptr as *mut f32, n_cap, s)?;
        let inj_cap_toks = self.inj_proj.len / (self.n_embd * 4);
        let max_ku_cap = self.block_size.min(16);
        let b_pad = if tot_acc <= 4 { 4 } else if tot_acc <= 8 { 8 } else if tot_acc <= 16 { 16 } else if tot_acc <= 32 { 32 } else { 64 };
        let can_inj_fast = !cfg!(target_os = "macos")
            && n_users <= 16
            && tot_acc <= 64
            && b_pad <= inj_cap_toks
            && max_acc_u <= max_ku_cap
            && self.dh <= 256
            && unsafe { ops_ext::rad_llm_multi_dev_ptrs_supported() != 0 };
        if can_inj_fast {
            let mut meta = [0i32; 96];
            for j in 0..tot_acc {
                meta[j] = flat_pos[j];
            }
            let mut cur_off = 0usize;
            for u in 0..n_users {
                meta[64 + u] = cur_off as i32;
                meta[80 + u] = acc_lens[u] as i32;
                cur_off += acc_lens[u];
            }
            let used_pin_inj = if let Some(ref pin) = self.h_pin_meta {
                if pin.len >= 96 * 4 {
                    unsafe {
                        std::ptr::copy_nonoverlapping(meta.as_ptr() as *const u8, pin.ptr as *mut u8, 96 * 4);
                        let rc = rad_hip::hipMemcpyAsync(self.d_inj_meta.ptr, pin.ptr as *const core::ffi::c_void, 96 * 4, rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, s);
                        rc == rad_hip::HIP_SUCCESS
                    }
                } else {
                    false
                }
            } else {
                false
            };
            if !used_pin_inj {
                let mb = unsafe { std::slice::from_raw_parts(meta.as_ptr() as *const u8, 96 * 4) };
                dev_copy_from(&mut self.d_inj_meta, mb, Some(s))?;
            }
            if self.d_multi_ptrs_seqs.as_slice() != seqs {
                let mut host_ptrs = vec![0u64; (self.layers.len() * 32).max(32)];
                for li in 0..self.layers.len() {
                    let base = li * 32;
                    for u in 0..n_users {
                        let (kc, vc, _) = self.slot_kv_ptrs(seqs[u], li);
                        host_ptrs[base + u] = kc as u64;
                        host_ptrs[base + 16 + u] = vc as u64;
                    }
                }
                let raw = unsafe { std::slice::from_raw_parts(host_ptrs.as_ptr() as *const u8, host_ptrs.len() * 8) };
                dev_copy_from(&mut self.d_multi_ptrs, raw, Some(s))?;
                self.d_multi_ptrs_seqs.clear();
                self.d_multi_ptrs_seqs.extend_from_slice(seqs);
            }
            let cap_max_i = max_cap_ctx.max(self.max_ctx) as i32;
            let can_graph = std::env::var("RAD_MULTI_GRAPH").map(|v| v != "0").unwrap_or(true)
                && std::env::var("RAD_NO_GRAPH").map(|v| v != "1").unwrap_or(true);
            let gkey = (n_users, b_pad);
            let mut ran = false;
            if can_graph {
                let have_g = self.multi_inj_graphs.iter().any(|(nu, bt, _)| *nu == gkey.0 && *bt == gkey.1);
                let failed_g = self.multi_inj_failed.iter().any(|k| *k == gkey);
                let warmed_g = self.multi_inj_warmed.iter().any(|k| *k == gkey);
                if !have_g && !failed_g {
                    if !warmed_g {
                        self.multi_inj_warmed.push(gkey);
                        if self.enqueue_inj_multi_body(s, n_users, b_pad, max_ku_cap, cap_max_i)? {
                            ran = true;
                        }
                    } else {
                        unsafe { rad_hip::hipStreamSynchronize(s) };
                        let mut cap_ok = false;
                        let cap = unsafe {
                            rad_hip::CapturedGraph::capture(|gs| {
                                if let Ok(true) = self.enqueue_inj_multi_body(gs, n_users, b_pad, max_ku_cap, cap_max_i) {
                                    cap_ok = true;
                                }
                            })
                        };
                        if let (true, Ok(g)) = (cap_ok, cap) {
                            if self.multi_inj_graphs.len() >= 32 {
                                self.multi_inj_graphs.remove(0);
                            }
                            self.multi_inj_graphs.push((gkey.0, gkey.1, g));
                        } else {
                            self.multi_inj_failed.push(gkey);
                        }
                    }
                }
                if !ran {
                    if let Some((_, _, ref g)) = self.multi_inj_graphs.iter().find(|(nu, bt, _)| *nu == gkey.0 && *bt == gkey.1) {
                        g.launch_on(s).map_err(rad_hip::HipFail)?;
                        ran = true;
                    }
                }
            }
            if !ran {
                if self.enqueue_inj_multi_body(s, n_users, b_pad, max_ku_cap, cap_max_i)? {
                    ran = true;
                }
            }
            if ran {
                for u in 0..n_users {
                    self.set_ctx_len_seq(seqs[u], pos0s[u] + acc_lens[u]);
                }
                return Ok(());
            }
        }
        let pb = unsafe { std::slice::from_raw_parts(flat_pos.as_ptr() as *const u8, tot_acc * 4) };
        dev_copy_from(&mut self.d_inj_pos, pb, Some(s))?;
        unsafe {
            if ops_ext::rad_llm_cap_gather_f32(s, self.d_inj_pos.ptr as *const f32, self.d_inj_kv_pos.ptr as *mut f32, std::ptr::null(), 1, tot_acc as i32, -1, 1) != 0 {
                rad_hip::hipMemcpyAsync(self.d_inj_kv_pos.ptr, self.d_inj_pos.ptr, tot_acc * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
            }
        }
        self.fc.matmul(s, self.inj_feats.ptr as *const f32, self.xq_buf.ptr, self.inj_proj.ptr as *mut f32, tot_acc)?;
        let inj_q8 = matches!(self.layers[0].wk.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
        let inj_fuse_q8 = if inj_q8 && !cfg!(target_os = "macos") && self.n_embd <= 8192 && (self.n_embd & 31) == 0 { 1 } else { 0 };
        unsafe {
            ops_ext::rad_llm_post_res_rmsnorm_q8(s, self.inj_proj.ptr as *mut f32, std::ptr::null(), std::ptr::null(), self.hidden_norm.ptr as *const f32, self.inj_norm.ptr as *mut f32, self.xq_buf.ptr, n_embd_i, tot_acc as i32, self.eps, 0.0, inj_fuse_q8);
            if inj_q8 && inj_fuse_q8 == 0 {
                ops::rad_quantize_q8_1(s, self.inj_norm.ptr as *const f32, self.xq_buf.ptr, n_embd_i, tot_acc as i32);
            }
        }
        for (li, l) in self.layers.iter().enumerate() {
            let mut kv_pair_done = false;
            if tot_acc >= 1
                && tot_acc <= 128
                && matches!(l.wk.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                && l.wk.fmt == l.wv.fmt
                && l.wk.bias.is_none()
                && l.wv.bias.is_none()
            {
                let k_arg = if l.wk.fmt == LinearFormat::Q8_0 { -(l.wk.n_in as i32) } else { l.wk.n_in as i32 };
                kv_pair_done = unsafe {
                    ops_ext::rad_llm_pair_q4_b14(
                        s,
                        l.wk.w.ptr as *const u8,
                        l.wv.w.ptr as *const u8,
                        self.xq_buf.ptr,
                        self.inj_k.ptr as *mut f32,
                        self.inj_v.ptr as *mut f32,
                        l.wk.n_out as i32,
                        l.wv.n_out as i32,
                        k_arg,
                        tot_acc as i32,
                    ) == 0
                };
            }
            if !kv_pair_done {
                l.wk.matmul_prequant(s, self.xq_buf.ptr, self.inj_norm.ptr as *const f32, self.inj_k.ptr as *mut f32, tot_acc)?;
                l.wv.matmul_prequant(s, self.xq_buf.ptr, self.inj_norm.ptr as *const f32, self.inj_v.ptr as *mut f32, tot_acc)?;
            }
            let qn_ptr = l.q_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
            let kn_ptr = l.k_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
            let mut inj_batched = false;
            if n_users >= 1 && n_users <= 256 && self.dh <= 256 {
                let mut kc_ptrs = vec![std::ptr::null_mut::<u16>(); n_users];
                let mut vc_ptrs = vec![std::ptr::null_mut::<u16>(); n_users];
                let mut offs_i = vec![0i32; n_users];
                let mut lens_i = vec![0i32; n_users];
                let mut caps_i = vec![0i32; n_users];
                let mut cur_off = 0usize;
                let mut max_len = 0usize;
                for u in 0..n_users {
                    let (kc, vc, cap_ctx) = self.slot_kv_ptrs(seqs[u], li);
                    kc_ptrs[u] = kc;
                    vc_ptrs[u] = vc;
                    offs_i[u] = cur_off as i32;
                    lens_i[u] = acc_lens[u] as i32;
                    caps_i[u] = cap_ctx as i32;
                    cur_off += acc_lens[u];
                    max_len = max_len.max(acc_lens[u]);
                }
                if max_len > 0 {
                    inj_batched = unsafe {
                        ops_ext::rad_llm_qk_norm_rope_kv_multi(
                            s, self.inj_q_dummy.ptr as *mut f32, self.inj_k.ptr as *mut f32, self.inj_v.ptr as *const f32,
                            qn_ptr, kn_ptr, kc_ptrs.as_ptr(), vc_ptrs.as_ptr(),
                            offs_i.as_ptr(), lens_i.as_ptr(), caps_i.as_ptr(),
                            self.d_inj_pos.ptr as *const i32, self.d_inj_kv_pos.ptr as *const i32,
                            n_users as i32, max_len as i32, 0, self.n_head_kv as i32,
                            self.dh as i32, self.dh as i32, self.rope_theta, self.eps, 1, 0.0, 1,
                        ) == 0
                    };
                }
            }
            if !inj_batched {
                let mut cur_off = 0usize;
                for u in 0..n_users {
                    let len = acc_lens[u];
                    if len == 0 {
                        continue;
                    }
                    let (kc, vc, cap_ctx) = self.slot_kv_ptrs(seqs[u], li);
                    unsafe {
                        ops_ext::rad_llm_qk_norm_rope_kv(
                            s,
                            self.inj_q_dummy.ptr as *mut f32,
                            (self.inj_k.ptr as *mut f32).add(cur_off * kv_dim),
                            (self.inj_v.ptr as *const f32).add(cur_off * kv_dim),
                            qn_ptr,
                            kn_ptr,
                            kc,
                            vc,
                            (self.d_inj_pos.ptr as *const i32).add(cur_off),
                            (self.d_inj_kv_pos.ptr as *const i32).add(cur_off),
                            len as i32,
                            self.n_head as i32,
                            self.n_head_kv as i32,
                            self.dh as i32,
                            self.dh as i32,
                            cap_ctx as i32,
                            self.rope_theta,
                            self.eps,
                            1,
                            0.0,
                            1,
                        );
                    }
                    cur_off += len;
                }
            }
        }
        for u in 0..n_users {
            self.set_ctx_len_seq(seqs[u], pos0s[u] + acc_lens[u]);
        }
        Ok(())
    }
}
