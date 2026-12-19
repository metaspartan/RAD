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
            let max_ubt_b = if cfg!(target_os = "macos") { 1024 } else { 64 };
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
            if n_users >= 2 && n_users <= 256 && self.dh <= 256 {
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

    pub fn draft_multi(
        &mut self,
        seqs: &[usize],
        anchor_toks: &[i32],
        target: &mut StandardLlm,
        max_k_per_user: usize,
    ) -> Result<Vec<Vec<i32>>> {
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
        dev_copy_from(&mut self.d_kv_pos, pb, Some(s))?;
        if let Some(ref mut df2) = self.df2_selector {
            dev_copy_from(&mut df2.d_draft_toks, tb, Some(s))?;
        }

        let _ = self.ensure_draft_vocab(target);
        let can_screen = target.can_screen_lm_head(1);
        let bounds_ok = (0..n_users).all(|u| pos0s[u] + bs <= self.slot_max_ctx(seqs[u]));
        let use_dev_ptrs = !cfg!(target_os = "macos")
            && unsafe { ops_ext::rad_llm_multi_dev_ptrs_supported() != 0 }
            && bounds_ok
            && n_users >= 2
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
        unsafe { rad_hip::hipStreamSynchronize(s); }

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
        for u in 0..n_users {
            let cap_ctx = self.slot_max_ctx(seqs[u]);
            if pos0s[u] + acc_lens[u] > cap_ctx {
                anyhow::bail!("ubtree multi context overflow seq={} {} + {} > {}", seqs[u], pos0s[u], acc_lens[u], cap_ctx);
            }
            for j in 0..acc_lens[u] {
                flat_nodes.push((offsets[u] + j) as i32);
                flat_pos.push((pos0s[u] + j) as i32);
            }
        }
        target.gather_tree_cap_feats_to_dev(&flat_nodes, self.inj_feats.ptr as *mut f32, n_cap, s)?;
        let pb = unsafe { std::slice::from_raw_parts(flat_pos.as_ptr() as *const u8, tot_acc * 4) };
        dev_copy_from(&mut self.d_inj_pos, pb, Some(s))?;
        dev_copy_from(&mut self.d_inj_kv_pos, pb, Some(s))?;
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
            l.wk.matmul_prequant(s, self.xq_buf.ptr, self.inj_norm.ptr as *const f32, self.inj_k.ptr as *mut f32, tot_acc)?;
            l.wv.matmul_prequant(s, self.xq_buf.ptr, self.inj_norm.ptr as *const f32, self.inj_v.ptr as *mut f32, tot_acc)?;
            let qn_ptr = l.q_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
            let kn_ptr = l.k_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
            let mut inj_batched = false;
            if n_users >= 2 && n_users <= 256 && self.dh <= 256 {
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
