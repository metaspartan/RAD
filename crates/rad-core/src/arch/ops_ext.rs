use rad_hip::HipStream;

extern "C" {
    pub fn rad_llm_embed_lookup(
        s: HipStream,
        embd: *const u8,
        d_toks: *const i32,
        out: *mut f32,
        n_embd: i32,
        b: i32,
        fmt: i32,
        scale: f32,
    ) -> i32;
    pub fn rad_llm_rmsnorm(
        s: HipStream,
        x: *const f32,
        w: *const f32,
        y: *mut f32,
        n: i32,
        b: i32,
        eps: f32,
        weight_offset: f32,
    ) -> i32;
    pub fn rad_llm_add_bias(s: HipStream, y: *mut f32, bias: *const f32, n: i32, b: i32) -> i32;
    pub fn rad_llm_qk_norm_rope_kv(
        s: HipStream,
        q: *mut f32,
        k: *mut f32,
        v: *const f32,
        q_norm_w: *const f32,
        k_norm_w: *const f32,
        kc: *mut u16,
        vc: *mut u16,
        d_pos: *const i32,
        d_kv_pos: *const i32,
        b: i32,
        n_head: i32,
        n_head_kv: i32,
        dh: i32,
        rope_dim: i32,
        max_ctx: i32,
        rope_theta: f32,
        eps: f32,
        neox: i32,
        norm_offset: f32,
        store_kv: i32,
    ) -> i32;
    pub fn rad_llm_gqa_decode(
        s: HipStream,
        q: *const f32,
        kc: *const u16,
        vc: *const u16,
        out: *mut f32,
        seq_len: i32,
        n_head: i32,
        n_head_kv: i32,
        dh: i32,
        max_ctx: i32,
        swa_window: i32,
        softcap: f32,
    ) -> i32;
    pub fn rad_llm_gqa_prefill(
        s: HipStream,
        q: *const f32,
        kc: *const u16,
        vc: *const u16,
        d_attn_mask: *const i32,
        out: *mut f32,
        pos0: i32,
        b: i32,
        n_head: i32,
        n_head_kv: i32,
        dh: i32,
        max_ctx: i32,
        swa_window: i32,
        softcap: f32,
        use_mask: i32,
    ) -> i32;
    pub fn rad_llm_act_mul_q8(
        s: HipStream,
        gate: *const f32,
        up: *const f32,
        out_f32: *mut f32,
        out_q8: *mut core::ffi::c_void,
        n: i32,
        b: i32,
        act_kind: i32,
        write_q8: i32,
    ) -> i32;
    pub fn rad_llm_res_add_batch(s: HipStream, x: *mut f32, delta: *const f32, n: i32, b: i32) -> i32;
    pub fn rad_llm_scale_add(
        s: HipStream,
        dst: *mut f32,
        src: *const f32,
        scale: f32,
        n: i32,
        b: i32,
    ) -> i32;
    pub fn rad_llm_gemm_q1_0(
        s: HipStream,
        w: *const u8,
        x: *const f32,
        y: *mut f32,
        n: i32,
        k: i32,
        b: i32,
    ) -> i32;
    pub fn rad_llm_gemm_q2_0(
        s: HipStream,
        w: *const u8,
        x: *const f32,
        y: *mut f32,
        n: i32,
        k: i32,
        b: i32,
    ) -> i32;
    pub fn rad_llm_lfm_shortconv(
        s: HipStream,
        bcx: *const f32,
        conv_w: *const f32,
        state: *mut f32,
        out: *mut f32,
        out_q8: *mut core::ffi::c_void,
        d_dim: i32,
        l_cache: i32,
        b: i32,
        write_q8: i32,
    ) -> i32;
    pub fn rad_llm_head_gate_mul(
        s: HipStream,
        attn_out: *mut f32,
        gate_logits: *const f32,
        out_q8: *mut core::ffi::c_void,
        n_head: i32,
        dh: i32,
        b: i32,
        write_q8: i32,
    ) -> i32;
    pub fn rad_llm_post_res_rmsnorm_q8(
        s: HipStream,
        cur: *mut f32,
        delta: *const f32,
        post_w: *const f32,
        norm_w: *const f32,
        norm_out: *mut f32,
        q8_out: *mut core::ffi::c_void,
        n: i32,
        b: i32,
        eps: f32,
        weight_offset: f32,
        write_q8: i32,
    ) -> i32;
    pub fn rad_llm_gu_act_q8_b1(
        s: HipStream,
        w_gate: *const u8,
        w_up: *const u8,
        xq: *const core::ffi::c_void,
        out_q8: *mut core::ffi::c_void,
        n_ff: i32,
        k_dim: i32,
        act_kind: i32,
    ) -> i32;
    pub fn rad_llm_qkv_b1(
        s: HipStream,
        wq: *const u8,
        wk: *const u8,
        wv: *const u8,
        xq: *const core::ffi::c_void,
        q_out: *mut f32,
        k_out: *mut f32,
        v_out: *mut f32,
        n_q: i32,
        n_kv: i32,
        k_dim: i32,
    ) -> i32;
    pub fn rad_llm_gu_act_q2_0_b1(
        s: HipStream,
        w_gate: *const u8,
        w_up: *const u8,
        x: *const f32,
        out: *mut f32,
        n_ff: i32,
        k_dim: i32,
        act_kind: i32,
    ) -> i32;
    pub fn rad_llm_qkv_q2_0_b1(
        s: HipStream,
        wq: *const u8,
        wk: *const u8,
        wv: *const u8,
        x: *const f32,
        q_out: *mut f32,
        k_out: *mut f32,
        v_out: *mut f32,
        n_q: i32,
        n_kv: i32,
        k_dim: i32,
    ) -> i32;
    pub fn rad_llm_fwht(
        s: HipStream,
        x: *const f32,
        signs: *const f32,
        y: *mut f32,
        dim: i32,
        b: i32,
        block_size: i32,
        inverse: i32,
        perm_hd: i32,
        perm_nk: i32,
        perm_rep: i32,
    ) -> i32;
    pub fn rad_llm_q_gate_split(
        s: HipStream,
        q_full: *const f32,
        q_out: *mut f32,
        gate_out: *mut f32,
        n_head: i32,
        dh: i32,
        b: i32,
    ) -> i32;
    pub fn rad_llm_elem_gate_mul(
        s: HipStream,
        attn_out: *mut f32,
        gate: *const f32,
        n: i32,
        b: i32,
    ) -> i32;
    pub fn rad_llm_gdn_conv_silu(
        s: HipStream,
        qkv: *const f32,
        conv_w: *const f32,
        conv_state: *mut f32,
        qkv_out: *mut f32,
        conv_dim: i32,
        d_conv: i32,
        b: i32,
    ) -> i32;
    pub fn rad_llm_gqa_decode_dpos(
        s: HipStream,
        q: *const f32,
        kc: *const u16,
        vc: *const u16,
        out: *mut f32,
        d_pos: *const i32,
        n_head: i32,
        n_head_kv: i32,
        dh: i32,
        max_ctx: i32,
        swa_window: i32,
        softcap: f32,
    ) -> i32;
    pub fn rad_cache_clear() -> i32;
    pub fn rad_llm_gdn_recur_norm_gate(
        s: HipStream,
        qkv_conv: *const f32,
        z: *const f32,
        alpha: *const f32,
        beta: *const f32,
        ssm_a: *const f32,
        ssm_dt: *const f32,
        ssm_norm: *const f32,
        ssm_state: *mut f32,
        out: *mut f32,
        n_k_heads: i32,
        n_v_heads: i32,
        head_dim: i32,
        b: i32,
        eps: f32,
    ) -> i32;

    pub fn rad_flux_adaln_mod(
        s: HipStream,
        x: *const f32,
        mod_vec: *const f32,
        y: *mut f32,
        dim: i32,
        seq_len: i32,
        eps: f32,
        mode: i32,
    ) -> i32;
    pub fn rad_flux_gated_res_add(
        s: HipStream,
        x: *mut f32,
        a: *const f32,
        b_in: *const f32,
        gate: *const f32,
        dim: i32,
        seq_len: i32,
    ) -> i32;
    pub fn rad_flux_qk_norm_rope(
        s: HipStream,
        q: *mut f32,
        k: *mut f32,
        norm_q: *const f32,
        norm_k: *const f32,
        cos_tbl: *const f32,
        sin_tbl: *const f32,
        seq_len: i32,
        n_head: i32,
        dh: i32,
        eps: f32,
    ) -> i32;
    pub fn rad_flux_bidir_attn(
        s: HipStream,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *mut f32,
        seq_len: i32,
        n_head: i32,
        dh: i32,
    ) -> i32;
    pub fn rad_flux_cross_attn(
        s: HipStream,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *mut f32,
        q_len: i32,
        kv_len: i32,
        n_head: i32,
        dh: i32,
        is_causal: i32,
    ) -> i32;
    pub fn rad_flux_vec_op(
        s: HipStream,
        a: *const f32,
        b: *const f32,
        y: *mut f32,
        n: i32,
        op: i32,
    ) -> i32;
    pub fn rad_flux_swiglu_split(
        s: HipStream,
        x: *const f32,
        out_f32: *mut f32,
        out_q8: *mut core::ffi::c_void,
        inner_dim: i32,
        seq_len: i32,
        write_q8: i32,
    ) -> i32;
    pub fn rad_flux_silu(s: HipStream, x: *const f32, y: *mut f32, n: i32) -> i32;
    pub fn rad_flux_euler_step(
        s: HipStream,
        latents: *mut f32,
        vel: *const f32,
        dt: f32,
        n: i32,
    ) -> i32;

    pub fn rad_vae_groupnorm_silu(
        s: HipStream,
        x: *const f32,
        w: *const f32,
        b: *const f32,
        y: *mut f32,
        c: i32,
        h: i32,
        w_sp: i32,
        groups: i32,
        eps: f32,
        do_silu: i32,
    ) -> i32;
    pub fn rad_vae_conv2d(
        s: HipStream,
        x: *const f32,
        weight: *const f32,
        bias: *const f32,
        y: *mut f32,
        cin: i32,
        cout: i32,
        hin: i32,
        win: i32,
        hout: i32,
        wout: i32,
        kh: i32,
        kw: i32,
        stride: i32,
        pad: i32,
    ) -> i32;
    pub fn rad_vae_upsample2x(
        s: HipStream,
        x: *const f32,
        y: *mut f32,
        c: i32,
        h: i32,
        w: i32,
    ) -> i32;
    pub fn rad_vae_mid_attn(
        s: HipStream,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *mut f32,
        c: i32,
        hw: i32,
    ) -> i32;
    pub fn rad_vae_bn_unpatchify(
        s: HipStream,
        latents_seq: *const f32,
        bn_mean: *const f32,
        bn_var: *const f32,
        out: *mut f32,
        c_lat: i32,
        lh: i32,
        lw: i32,
        eps: f32,
    ) -> i32;
    pub fn rad_vae_patchify_bn(
        s: HipStream,
        latents: *const f32,
        bn_mean: *const f32,
        bn_var: *const f32,
        out_seq: *mut f32,
        c_lat: i32,
        lh: i32,
        lw: i32,
        eps: f32,
    ) -> i32;
    pub fn rad_vae_rmsnorm_silu(
        s: HipStream,
        x: *const f32,
        gamma: *const f32,
        y: *mut f32,
        c: i32,
        h: i32,
        w_sp: i32,
        do_silu: i32,
    ) -> i32;
    pub fn rad_vae_dup_up2x_add(
        s: HipStream,
        x: *const f32,
        y: *mut f32,
        c_in: i32,
        c_out: i32,
        h: i32,
        w_sp: i32,
        factor_t: i32,
    ) -> i32;
}

#[cfg(target_os = "macos")]
extern "C" {
    pub fn rad_mtl_flush_async(s: HipStream);
    pub fn rad_ane_llm_ffn_split(n_embd: i32, n_ff: i32, b: i32, fmt: i32, act_kind: i32) -> i32;
    pub fn rad_ane_llm_swiglu_ffn(
        s: HipStream,
        w_gate: *const u8,
        w_up: *const u8,
        w_down: *const u8,
        fmt: i32,
        x: *const f32,
        y: *mut f32,
        n_embd: i32,
        n_ff: i32,
        b_ane: i32,
        act_kind: i32,
        need_sync: i32,
    ) -> i32;
    pub fn rad_ane_llm_swiglu_prewarm(
        w_gate: *const *const u8,
        w_up: *const *const u8,
        w_down: *const *const u8,
        fmts: *const i32,
        n_ffs: *const i32,
        n_layers: i32,
        n_embd: i32,
        act_kind: i32,
    );
    pub fn rad_llm_post_res_rmsnorm_fwht(
        s: HipStream,
        cur: *mut f32,
        delta: *const f32,
        post_w: *const f32,
        norm_w: *const f32,
        signs: *const f32,
        norm_out: *mut f32,
        rot_out: *mut f32,
        n: i32,
        b: i32,
        eps: f32,
        weight_offset: f32,
        write_norm: i32,
    ) -> i32;
    pub fn rad_llm_gemv_f16_pair_b1(
        s: HipStream,
        wa: *const f32,
        wb: *const f32,
        x: *const f32,
        ya: *mut f32,
        yb: *mut f32,
        n_a: i32,
        n_b: i32,
        k: i32,
    ) -> i32;
    pub fn rad_llm_act_mul_fwht(
        s: HipStream,
        gate: *const f32,
        up: *const f32,
        signs: *const f32,
        rot_out: *mut f32,
        n: i32,
        b: i32,
        act_kind: i32,
    ) -> i32;
    pub fn rad_llm_gdn_recur_norm_gate_fwht(
        s: HipStream,
        qkv_conv: *const f32,
        z: *const f32,
        alpha: *const f32,
        beta: *const f32,
        ssm_a: *const f32,
        ssm_dt: *const f32,
        ssm_norm: *const f32,
        ssm_state: *mut f32,
        out: *mut f32,
        signs: *const f32,
        rot_out: *mut f32,
        n_k_heads: i32,
        n_v_heads: i32,
        head_dim: i32,
        b: i32,
        rep: i32,
        eps: f32,
    ) -> i32;
    pub fn rad_llm_elem_gate_mul_fwht(
        s: HipStream,
        attn_in: *const f32,
        gate: *const f32,
        signs: *const f32,
        rot_out: *mut f32,
        n: i32,
        b: i32,
    ) -> i32;
    pub fn rad_llm_prepack_q2_0(
        s: HipStream,
        w: *const u8,
        n: i32,
        k: i32,
    ) -> i32;
}
