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
    #[cfg(target_os = "macos")]
    pub fn rad_llm_qkvg_q4_b1(
        s: HipStream,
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
    ) -> i32;
    #[cfg(target_os = "macos")]
    pub fn rad_llm_qkvg_q4_b4(
        s: HipStream,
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
    ) -> i32;
    #[cfg(target_os = "macos")]
    pub fn rad_llm_elem_gate_mul_q8(
        s: HipStream,
        attn_in: *const f32,
        gate: *const f32,
        out_q8: *mut core::ffi::c_void,
        n: i32,
        b: i32,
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
    pub fn rad_mtl_is_compact_nax() -> i32;
    pub fn rad_ane_calls_total() -> u64;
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

extern "C" {
    pub fn rad_llm_gqa_tree(
        s: HipStream,
        q: *const f32,
        kc: *const u16,
        vc: *const u16,
        d_tree_anc: *const u64,
        out: *mut f32,
        pos0: i32,
        b: i32,
        n_head: i32,
        n_head_kv: i32,
        dh: i32,
        max_ctx: i32,
        swa_window: i32,
        softcap: f32,
    ) -> i32;
    pub fn rad_llm_gqa_tree_dpos(
        s: HipStream,
        q: *const f32,
        kc: *const u16,
        vc: *const u16,
        d_tree_anc: *const u64,
        out: *mut f32,
        d_pos0: *const i32,
        b: i32,
        n_head: i32,
        n_head_kv: i32,
        dh: i32,
        max_ctx: i32,
        swa_window: i32,
        softcap: f32,
    ) -> i32;
    pub fn rad_llm_kv_compact_tree(
        s: HipStream,
        kc: *mut u16,
        vc: *mut u16,
        d_path: *const i32,
        pos0: i32,
        max_ctx: i32,
        n_head_kv: i32,
        dh: i32,
        n_acc: i32,
    ) -> i32;
    pub fn rad_llm_gdn_conv_silu_tree(
        s: HipStream,
        qkv: *const f32,
        conv_w: *const f32,
        conv_state: *const f32,
        d_tree_parent: *const i32,
        qkv_out: *mut f32,
        conv_dim: i32,
        d_conv: i32,
        b: i32,
    ) -> i32;
    pub fn rad_llm_gdn_recur_tree(
        s: HipStream,
        qkv_conv: *const f32,
        z: *const f32,
        alpha: *const f32,
        beta: *const f32,
        ssm_a: *const f32,
        ssm_dt: *const f32,
        ssm_norm: *const f32,
        ssm_state: *const f32,
        tree_ssm: *mut f32,
        d_tree_parent: *const i32,
        out: *mut f32,
        n_k_heads: i32,
        n_v_heads: i32,
        head_dim: i32,
        b: i32,
        eps: f32,
    ) -> i32;
    pub fn rad_llm_gdn_recur_tree_roll(
        s: HipStream,
        prev_qkv_raw: *const f32,
        prev_qkv_conv: *const f32,
        prev_alpha: *const f32,
        prev_beta: *const f32,
        d_prev_path: *const i32,
        d_prev_nacc: *const i32,
        qkv_raw: *const f32,
        conv_w: *const f32,
        qkv_conv: *mut f32,
        z: *const f32,
        alpha: *const f32,
        beta: *const f32,
        ssm_a: *const f32,
        ssm_dt: *const f32,
        ssm_norm: *const f32,
        conv_state: *mut f32,
        ssm_state: *mut f32,
        tree_ssm: *mut f32,
        d_tree_parent: *const i32,
        out: *mut f32,
        conv_dim: i32,
        d_conv: i32,
        n_k_heads: i32,
        n_v_heads: i32,
        head_dim: i32,
        b: i32,
        eps: f32,
    ) -> i32;
    pub fn rad_llm_gdn_commit_path(
        s: HipStream,
        qkv_raw: *const f32,
        qkv_conv: *const f32,
        alpha: *const f32,
        beta: *const f32,
        ssm_a: *const f32,
        ssm_dt: *const f32,
        d_path: *const i32,
        conv_state: *mut f32,
        ssm_state: *mut f32,
        conv_dim: i32,
        d_conv: i32,
        n_k_heads: i32,
        n_v_heads: i32,
        head_dim: i32,
        n_acc: i32,
        eps: f32,
    ) -> i32;
    pub fn rad_llm_gdn_recur_chain_multi(
        s: HipStream,
        qkv_raw: *const f32,
        conv_w: *const f32,
        qkv_conv: *mut f32,
        z: *const f32,
        alpha: *const f32,
        beta: *const f32,
        ssm_a: *const f32,
        ssm_dt: *const f32,
        ssm_norm: *const f32,
        conv_ptrs: *const *mut f32,
        ssm_ptrs: *const *mut f32,
        offsets: *const i32,
        lengths: *const i32,
        out: *mut f32,
        conv_dim: i32,
        d_conv: i32,
        n_k_heads: i32,
        n_v_heads: i32,
        head_dim: i32,
        n_users: i32,
        eps: f32,
    ) -> i32;
    pub fn rad_llm_gdn_commit_path_multi(
        s: HipStream,
        qkv_raw: *const f32,
        qkv_conv: *const f32,
        alpha: *const f32,
        beta: *const f32,
        ssm_a: *const f32,
        ssm_dt: *const f32,
        conv_ptrs: *const *mut f32,
        ssm_ptrs: *const *mut f32,
        offsets: *const i32,
        acc_lens: *const i32,
        conv_dim: i32,
        d_conv: i32,
        n_k_heads: i32,
        n_v_heads: i32,
        head_dim: i32,
        n_users: i32,
        eps: f32,
    ) -> i32;
    pub fn rad_llm_topk64_rows(
        s: HipStream,
        logits: *const f32,
        out_vals: *mut f32,
        out_ids: *mut i32,
        vocab_size: i32,
        n_rows: i32,
    ) -> i32;
    pub fn rad_llm_silu(
        s: HipStream,
        x: *mut f32,
        n: i32,
    ) -> i32;
    pub fn rad_llm_tq_store_kv(
        s: HipStream,
        k_in: *const f32,
        v_in: *const f32,
        k_tq: *mut u32,
        v_tq: *mut u32,
        d_kv_pos: *const i32,
        b: i32,
        n_head_kv: i32,
        dh: i32,
        bits: i32,
    ) -> i32;
    pub fn rad_llm_gqa_decode_tq(
        s: HipStream,
        q: *const f32,
        k_tq: *const u32,
        v_tq: *const u32,
        out: *mut f32,
        seq_len: i32,
        n_head: i32,
        n_head_kv: i32,
        dh: i32,
        swa_window: i32,
        softcap: f32,
        bits: i32,
    ) -> i32;
    pub fn rad_llm_gqa_batch_tq(
        s: HipStream,
        q: *const f32,
        k_tq: *const u32,
        v_tq: *const u32,
        d_tree_anc: *const u64,
        out: *mut f32,
        pos0: i32,
        b: i32,
        n_head: i32,
        n_head_kv: i32,
        dh: i32,
        swa_window: i32,
        softcap: f32,
        bits: i32,
        is_tree: i32,
    ) -> i32;
    pub fn rad_llm_gqa_batch_tq_dpos(
        s: HipStream,
        q: *const f32,
        k_tq: *const u32,
        v_tq: *const u32,
        d_tree_anc: *const u64,
        out: *mut f32,
        d_pos0: *const i32,
        b: i32,
        n_head: i32,
        n_head_kv: i32,
        dh: i32,
        swa_window: i32,
        softcap: f32,
        bits: i32,
        is_tree: i32,
    ) -> i32;
    pub fn rad_llm_tq_compact_tree(
        s: HipStream,
        k_tq: *mut u32,
        v_tq: *mut u32,
        d_path: *const i32,
        pos0: i32,
        n_head_kv: i32,
        dh: i32,
        bits: i32,
        n_acc: i32,
    ) -> i32;
    pub fn rad_llm_hc_init(
        s: HipStream,
        x_in: *const f32,
        streams: *mut f32,
        n_embd: i32,
        hc_mult: i32,
        b: i32,
    ) -> i32;
    pub fn rad_llm_hc_group_rmsnorm(
        s: HipStream,
        streams: *const f32,
        w_norm: *const f32,
        norm_buf: *mut f32,
        n_embd: i32,
        hc_mult: i32,
        b: i32,
        eps: f32,
    ) -> i32;
    pub fn rad_llm_hc_scale_silu(
        s: HipStream,
        x: *mut f32,
        scale: f32,
        n: i32,
    ) -> i32;
    pub fn rad_llm_hc_mean_collapse(
        s: HipStream,
        src: *const f32,
        gate: *const f32,
        dst: *mut f32,
        n_embd: i32,
        hc_mult: i32,
        b: i32,
    ) -> i32;
    pub fn rad_llm_hc_inject(
        s: HipStream,
        streams: *mut f32,
        norm_buf: *const f32,
        delta: *const f32,
        inject_w: *const f32,
        n_embd: i32,
        hc_mult: i32,
        b: i32,
    ) -> i32;
    pub fn rad_llm_shared_gate(
        s: HipStream,
        norm_buf: *const f32,
        gate_w: *const f32,
        proj_out: *mut f32,
        n_embd: i32,
        b: i32,
    ) -> i32;
    pub fn rad_llm_moe_route_topk(
        s: HipStream,
        logits: *const f32,
        bias: *const f32,
        d_itop: *mut i32,
        d_wtop: *mut f32,
        n_exp: i32,
        topk: i32,
        b: i32,
        use_sigmoid: i32,
        norm_topk: i32,
        scale: f32,
    ) -> i32;
    pub fn rad_llm_moe_route_and_group(
        s: HipStream,
        logits: *const f32,
        d_itop: *mut i32,
        d_wtop: *mut f32,
        d_act_exps: *mut i32,
        d_exp_offsets: *mut i32,
        d_exp_pairs: *mut i32,
        d_n_act: *mut i32,
        n_exp: i32,
        topk: i32,
        b: i32,
        scale: f32,
    ) -> i32;
    pub fn rad_llm_moe_gu_act_q4_0(
        s: HipStream,
        w_gate_exps: *const u8,
        w_up_exps: *const u8,
        xq: *const core::ffi::c_void,
        d_itop: *const i32,
        act_q8: *mut core::ffi::c_void,
        n_ff: i32,
        k_dim: i32,
        topk: i32,
        b: i32,
        act_kind: i32,
    ) -> i32;
    pub fn rad_llm_moe_dn_q4_0(
        s: HipStream,
        w_down_exps: *const u8,
        act_q8: *const core::ffi::c_void,
        d_itop: *const i32,
        d_wtop: *const f32,
        out_f32: *mut f32,
        n_embd: i32,
        n_ff: i32,
        topk: i32,
        b: i32,
    ) -> i32;
    pub fn rad_flux_adaln_mod_q8(
        s: HipStream,
        x: *const f32,
        mod_vec: *const f32,
        y: *mut f32,
        q8_out: *mut core::ffi::c_void,
        dim: i32,
        seq_len: i32,
        eps: f32,
        mode: i32,
        write_q8: i32,
    ) -> i32;
    pub fn rad_llm_mtp_pre_fc(
        s: HipStream,
        emb: *const f32,
        hid: *const f32,
        w_emb: *const f32,
        w_hid: *const f32,
        out_concat: *mut f32,
        n_embd: i32,
        b: i32,
        eps: f32,
        offset: f32,
    ) -> i32;
    pub fn rad_llm_situ_mul(
        s: HipStream,
        gate: *const f32,
        up: *const f32,
        out: *mut f32,
        n: i32,
        beta: f32,
    ) -> i32;
    pub fn rad_llm_sample_topk_topp(
        s: HipStream,
        logits: *const f32,
        d_out_tok: *mut i32,
        vocab: i32,
        b: i32,
        temp: f32,
        top_k: i32,
        top_p: f32,
        min_p: f32,
        seed: u64,
    ) -> i32;
    pub fn rad_llm_moe_group_experts(
        s: HipStream,
        d_itop: *const i32,
        d_act_exps: *mut i32,
        d_exp_offsets: *mut i32,
        d_exp_pairs: *mut i32,
        d_n_act: *mut i32,
        n_exp: i32,
        total_pairs: i32,
    ) -> i32;
    pub fn rad_llm_moe_gu_act_grouped_q4_0(
        s: HipStream,
        w_gate_exps: *const u8,
        w_up_exps: *const u8,
        xq: *const core::ffi::c_void,
        d_act_exps: *const i32,
        d_exp_offsets: *const i32,
        d_exp_pairs: *const i32,
        d_n_act: *const i32,
        act_q8: *mut core::ffi::c_void,
        n_ff: i32,
        k_dim: i32,
        topk: i32,
        n_exp: i32,
        total_pairs: i32,
        act_kind: i32,
    ) -> i32;
    pub fn rad_llm_moe_dn_grouped_q4_0(
        s: HipStream,
        w_down_exps: *const u8,
        act_q8: *const core::ffi::c_void,
        d_wtop: *const f32,
        d_act_exps: *const i32,
        d_exp_offsets: *const i32,
        d_exp_pairs: *const i32,
        d_n_act: *const i32,
        out_f32: *mut f32,
        n_embd: i32,
        n_ff: i32,
        topk: i32,
        n_exp: i32,
        total_pairs: i32,
    ) -> i32;
    pub fn rad_llm_moe_nvfp4_supported() -> i32;
    pub fn rad_llm_moe_gu_act_nvfp4(
        s: HipStream,
        w_gate_exps: *const u8,
        w_up_exps: *const u8,
        s2_gate: *const f32,
        s2_up: *const f32,
        x_f32: *const f32,
        d_itop: *const i32,
        act_f16: *mut core::ffi::c_void,
        n_ff: i32,
        k_dim: i32,
        topk: i32,
        b: i32,
        act_kind: i32,
    ) -> i32;
    pub fn rad_llm_moe_dn_nvfp4(
        s: HipStream,
        w_down_exps: *const u8,
        s2_down: *const f32,
        act_f16: *const core::ffi::c_void,
        d_itop: *const i32,
        d_wtop: *const f32,
        out_f32: *mut f32,
        n_embd: i32,
        n_ff: i32,
        topk: i32,
        b: i32,
    ) -> i32;
    pub fn rad_llm_moe_gu_act_grouped_nvfp4(
        s: HipStream,
        w_gate_exps: *const u8,
        w_up_exps: *const u8,
        s2_gate: *const f32,
        s2_up: *const f32,
        x_f32: *const f32,
        d_act_exps: *const i32,
        d_exp_offsets: *const i32,
        d_exp_pairs: *const i32,
        d_n_act: *const i32,
        act_f16: *mut core::ffi::c_void,
        n_ff: i32,
        k_dim: i32,
        topk: i32,
        n_exp: i32,
        total_pairs: i32,
        act_kind: i32,
    ) -> i32;
    pub fn rad_llm_moe_dn_grouped_nvfp4(
        s: HipStream,
        w_down_exps: *const u8,
        s2_down: *const f32,
        act_f16: *const core::ffi::c_void,
        d_wtop: *const f32,
        d_act_exps: *const i32,
        d_exp_offsets: *const i32,
        d_exp_pairs: *const i32,
        d_n_act: *const i32,
        out_f32: *mut f32,
        n_embd: i32,
        n_ff: i32,
        topk: i32,
        n_exp: i32,
        total_pairs: i32,
    ) -> i32;
    pub fn rad_llm_ple_dequant_iq4nl_q8(
        s: HipStream,
        raw: *const u8,
        q8_out: *mut core::ffi::c_void,
        dim: i32,
        b: i32,
    ) -> i32;
    pub fn rad_llm_ple_gate_val(
        s: HipStream,
        key_normed: *const f32,
        q_normed: *const f32,
        val: *const f32,
        gv_out: *mut f32,
        n_embd: i32,
        hc_mult: i32,
        b: i32,
    ) -> i32;
    pub fn rad_llm_ple_conv_add(
        s: HipStream,
        gv: *const f32,
        gv_normed: *const f32,
        conv_w: *const f32,
        conv_state: *mut f32,
        streams: *mut f32,
        hc_dim: i32,
        kern: i32,
        dil: i32,
        b: i32,
    ) -> i32;
    pub fn rad_llm_ple_conv_add_tree(
        s: HipStream,
        gv: *const f32,
        gv_normed: *const f32,
        conv_w: *const f32,
        conv_state: *const f32,
        d_parent: *const i32,
        streams: *mut f32,
        hc_dim: i32,
        kern: i32,
        dil: i32,
        b: i32,
    ) -> i32;
    pub fn rad_llm_hc_group_rmsnorm_q8(
        s: HipStream,
        streams: *const f32,
        w_norm: *const f32,
        norm_buf: *mut f32,
        q8_out: *mut core::ffi::c_void,
        n_embd: i32,
        hc_mult: i32,
        b: i32,
        eps: f32,
        write_q8: i32,
    ) -> i32;
    pub fn rad_llm_hc_scale_silu_inject_q8(
        s: HipStream,
        low_in: *const f32,
        low_out: *mut f32,
        inject_g: *mut f32,
        q8_out: *mut core::ffi::c_void,
        low_stride: i32,
        low_rank: i32,
        hc_mult: i32,
        b: i32,
        write_q8: i32,
    ) -> i32;
    pub fn rad_llm_hc_mean_collapse_q8(
        s: HipStream,
        src: *const f32,
        gate: *const f32,
        dst: *mut f32,
        q8_out: *mut core::ffi::c_void,
        n_embd: i32,
        hc_mult: i32,
        b: i32,
        write_q8: i32,
    ) -> i32;
    pub fn rad_llm_hc_inject_scalars(
        s: HipStream,
        streams: *mut f32,
        delta: *const f32,
        inject_g: *const f32,
        n_embd: i32,
        hc_mult: i32,
        b: i32,
    ) -> i32;
    pub fn rad_llm_gdn_conv_silu_multi(
        s: HipStream,
        qkv: *const f32,
        conv_w: *const f32,
        conv_ptrs: *const *mut f32,
        qkv_out: *mut f32,
        conv_dim: i32,
        d_conv: i32,
        b: i32,
    ) -> i32;
    pub fn rad_llm_gdn_recur_norm_gate_multi(
        s: HipStream,
        qkv_conv: *const f32,
        z: *const f32,
        alpha: *const f32,
        beta: *const f32,
        ssm_a: *const f32,
        ssm_dt: *const f32,
        ssm_norm: *const f32,
        ssm_ptrs: *const *mut f32,
        out: *mut f32,
        n_k_heads: i32,
        n_v_heads: i32,
        head_dim: i32,
        b: i32,
        eps: f32,
    ) -> i32;
    pub fn rad_llm_ple_conv_commit(
        s: HipStream,
        gv_normed: *const f32,
        d_path: *const i32,
        conv_state: *mut f32,
        hc_dim: i32,
        hist: i32,
        n_acc: i32,
    ) -> i32;
    pub fn rad_llm_shared_gate_res_hc_inject(
        s: HipStream,
        norm_buf: *const f32,
        gate_w: *const f32,
        sh_out: *const f32,
        moe_accum: *const f32,
        streams: *mut f32,
        inject_g: *const f32,
        n_embd: i32,
        hc_mult: i32,
        b: i32,
    ) -> i32;
    pub fn rad_llm_hc_inject_group_rmsnorm_q8(
        s: HipStream,
        streams: *mut f32,
        delta: *const f32,
        inject_g: *const f32,
        w_norm: *const f32,
        norm_buf: *mut f32,
        q8_out: *mut core::ffi::c_void,
        n_embd: i32,
        hc_mult: i32,
        b: i32,
        eps: f32,
        write_q8: i32,
    ) -> i32;
    pub fn rad_llm_shared_gate_res_hc_inject_group_rmsnorm_q8(
        s: HipStream,
        norm_in: *const f32,
        gate_w: *const f32,
        sh_out: *const f32,
        moe_accum: *const f32,
        streams: *mut f32,
        inject_g: *const f32,
        w_next: *const f32,
        next_norm_buf: *mut f32,
        q8_out: *mut core::ffi::c_void,
        n_embd: i32,
        hc_mult: i32,
        b: i32,
        eps: f32,
        write_q8: i32,
    ) -> i32;
    pub fn rad_llm_hc_down_silu_inject_q4(
        s: HipStream,
        w_down: *const u8,
        xq: *const core::ffi::c_void,
        q8_out: *mut core::ffi::c_void,
        inject_g: *mut f32,
        n_out: i32,
        low_rank: i32,
        k_dim: i32,
        hc_mult: i32,
        b: i32,
        fused_inject: i32,
    ) -> i32;
    pub fn rad_llm_hc_up_collapse_q4(
        s: HipStream,
        w_up: *const u8,
        xq: *const core::ffi::c_void,
        norm_buf: *const f32,
        dst: *mut f32,
        q8_out: *mut core::ffi::c_void,
        n_embd: i32,
        low_rank: i32,
        hc_mult: i32,
        b: i32,
        write_q8: i32,
    ) -> i32;
    pub fn rad_llm_hc_ring_prefill(
        s: HipStream,
        is_shared_moe: i32,
        norm_in: *const f32,
        gate_w: *const f32,
        delta_or_sh: *const f32,
        moe_accum: *const f32,
        streams: *mut f32,
        inject_g: *mut f32,
        w_norm: *const f32,
        w_down: *const u8,
        down_is_q8: i32,
        down_n_out: i32,
        low_rank: i32,
        w_up: *const u8,
        up_is_q8: i32,
        dst: *mut f32,
        q8_out: *mut core::ffi::c_void,
        n_embd: i32,
        hc_mult: i32,
        b: i32,
        eps: f32,
        skip_f32_dst: i32,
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
    pub fn rad_llm_gemv_f16_pair_b4(
        s: HipStream,
        wa: *const f32,
        wb: *const f32,
        x: *const f32,
        ya: *mut f32,
        yb: *mut f32,
        n_a: i32,
        n_b: i32,
        k: i32,
        b: i32,
    ) -> i32;
    #[cfg(target_os = "macos")]
    pub fn rad_mtl_expect_f16_out(dst: *const core::ffi::c_void);
    pub fn rad_llm_gu_act_q4_b4(
        s: HipStream,
        w_gate: *const u8,
        w_up: *const u8,
        xq: *const core::ffi::c_void,
        act_q8: *mut core::ffi::c_void,
        n_ff: i32,
        k_dim: i32,
        b: i32,
        act_kind: i32,
    ) -> i32;
    pub fn rad_llm_pair_q4_b14(
        s: HipStream,
        wa: *const u8,
        wb: *const u8,
        xq: *const core::ffi::c_void,
        ya: *mut f32,
        yb: *mut f32,
        n_a: i32,
        n_b: i32,
        k: i32,
        b: i32,
    ) -> i32;
    pub fn rad_llm_qkv_q4_b4(
        s: HipStream,
        wq: *const u8,
        wk: *const u8,
        wv: *const u8,
        xq: *const core::ffi::c_void,
        q: *mut f32,
        k: *mut f32,
        v: *mut f32,
        n_q: i32,
        n_kv: i32,
        k_dim: i32,
        b: i32,
    ) -> i32;
    pub fn rad_llm_cap_pack_f32(
        s: HipStream,
        src: *const f32,
        dst: *mut f32,
        n_embd: i32,
        n_cap: i32,
        ci: i32,
        skip: i32,
        keep: i32,
    ) -> i32;
    pub fn rad_llm_cap_gather_f32(
        s: HipStream,
        src: *const f32,
        dst: *mut f32,
        path_host: *const i32,
        cap_b: i32,
        n_embd: i32,
        n_cap: i32,
        n_tok: i32,
    ) -> i32;
    pub fn rad_llm_gqa_tree_dpos_multi(
        s: HipStream,
        q: *const f32,
        kc_ptrs: *const *const u16,
        vc_ptrs: *const *const u16,
        offsets: *const i32,
        lengths: *const i32,
        pos0_imms: *const i32,
        d_tree_anc: *const u64,
        out: *mut f32,
        d_kv_pos: *const i32,
        n_users: i32,
        max_ku: i32,
        n_head: i32,
        n_head_kv: i32,
        dh: i32,
        swa_window: i32,
        softcap: f32,
        use_dpos: i32,
    ) -> i32;
    pub fn rad_llm_qk_norm_rope_kv_multi(
        s: HipStream,
        q: *mut f32,
        k: *mut f32,
        v: *const f32,
        q_norm_w: *const f32,
        k_norm_w: *const f32,
        kc_ptrs: *const *mut u16,
        vc_ptrs: *const *mut u16,
        offsets: *const i32,
        lengths: *const i32,
        cap_ctxs: *const i32,
        d_pos: *const i32,
        d_kv_pos: *const i32,
        n_users: i32,
        max_ku: i32,
        n_head: i32,
        n_head_kv: i32,
        dh: i32,
        rope_dim: i32,
        rope_theta: f32,
        eps: f32,
        neox: i32,
        norm_offset: f32,
        store_kv: i32,
    ) -> i32;
    pub fn rad_llm_gdn_recur_chain_multi_roll(
        s: HipStream,
        prev_qkv_raw: *const f32,
        prev_qkv_conv: *const f32,
        prev_alpha: *const f32,
        prev_beta: *const f32,
        d_prev_offs: *const i32,
        d_prev_accs: *const i32,
        qkv_raw: *const f32,
        conv_w: *const f32,
        qkv_conv: *mut f32,
        z: *const f32,
        alpha: *const f32,
        beta: *const f32,
        ssm_a: *const f32,
        ssm_dt: *const f32,
        ssm_norm: *const f32,
        conv_ptrs: *const *mut f32,
        ssm_ptrs: *const *mut f32,
        offsets: *const i32,
        lengths: *const i32,
        out: *mut f32,
        conv_dim: i32,
        d_conv: i32,
        n_k_heads: i32,
        n_v_heads: i32,
        head_dim: i32,
        n_users: i32,
        eps: f32,
    ) -> i32;
    pub fn rad_llm_q2u_subset_pack(
        s: HipStream,
        w_exact: *const u8,
        n_vocab: i32,
        k_dim: i32,
        d_sub_ids: *const i32,
        n_sub: i32,
        start_idx: i32,
    ) -> i32;
    pub fn rad_llm_lm_head_screen_sample(
        s: HipStream,
        w_exact: *const u8,
        w_fmt: i32,
        xq: *const core::ffi::c_void,
        x_f32: *const f32,
        n_vocab: i32,
        k_dim: i32,
        b: i32,
        use_subset: i32,
        n_sub: i32,
        softcap: f32,
        temp: f32,
        top_k: i32,
        top_p: f32,
        min_p: f32,
        seed: u64,
        d_tok_out: *mut i32,
        d_conf_out: *mut f32,
    ) -> i32;
    pub fn rad_llm_tq_store_kv_multi(
        s: HipStream,
        k_in: *const f32,
        v_in: *const f32,
        k_ptrs: *const *mut u32,
        v_ptrs: *const *mut u32,
        d_kv_pos: *const i32,
        b: i32,
        n_head_kv: i32,
        dh: i32,
        bits: i32,
    ) -> i32;
    pub fn rad_llm_tq_store_kv_multi_dev(
        s: HipStream,
        k_in: *const f32,
        v_in: *const f32,
        k_ptrs: *const *mut u32,
        v_ptrs: *const *mut u32,
        offsets: *const i32,
        lengths: *const i32,
        d_kv_pos: *const i32,
        n_users: i32,
        max_ku: i32,
        n_head_kv: i32,
        dh: i32,
        bits: i32,
    ) -> i32;
    pub fn rad_llm_gqa_batch_tq_dpos_multi(
        s: HipStream,
        q: *const f32,
        kc_ptrs: *const *const u32,
        vc_ptrs: *const *const u32,
        offsets: *const i32,
        lengths: *const i32,
        pos0_imms: *const i32,
        d_tree_anc: *const u64,
        out: *mut f32,
        d_kv_pos: *const i32,
        n_users: i32,
        max_ku: i32,
        n_head: i32,
        n_head_kv: i32,
        dh: i32,
        swa_window: i32,
        softcap: f32,
        bits: i32,
        use_dpos: i32,
    ) -> i32;
    pub fn rad_llm_gemm_q4_f32_try(
        s: HipStream,
        w: *const u8,
        x_f32: *const f32,
        y_f32: *mut f32,
        n: i32,
        k: i32,
        b: i32,
    ) -> i32;
    pub fn rad_llm_gemm_q8_f32_try(
        s: HipStream,
        w: *const u8,
        x_f32: *const f32,
        y_f32: *mut f32,
        n: i32,
        k: i32,
        b: i32,
    ) -> i32;
    pub fn rad_llm_gqa_decode_tq_multi(
        s: HipStream,
        q: *const f32,
        k_ptrs: *const *const u32,
        v_ptrs: *const *const u32,
        out: *mut f32,
        d_kv_pos: *const i32,
        b: i32,
        n_head: i32,
        n_head_kv: i32,
        dh: i32,
        swa_window: i32,
        softcap: f32,
        bits: i32,
    ) -> i32;
    pub fn rad_llm_kv_store_f16_multi(
        s: HipStream,
        k_in: *const f32,
        v_in: *const f32,
        k_ptrs: *const *mut u16,
        v_ptrs: *const *mut u16,
        d_kv_pos: *const i32,
        b: i32,
        n_head_kv: i32,
        dh: i32,
        max_ctx: i32,
    ) -> i32;
    pub fn rad_llm_gqa_decode_f16_multi(
        s: HipStream,
        q: *const f32,
        k_ptrs: *const *const u16,
        v_ptrs: *const *const u16,
        out: *mut f32,
        d_kv_pos: *const i32,
        b: i32,
        n_head: i32,
        n_head_kv: i32,
        dh: i32,
        max_ctx: i32,
        swa_window: i32,
        softcap: f32,
    ) -> i32;
    pub fn rad_llm_qsa_prep(
        s: HipStream,
        q_idx: *const f32,
        k_raw_in: *const f32,
        q_norm_w: *const f32,
        k_norm_w: *const f32,
        k_raw_cache: *mut u16,
        k_pool_cache: *mut u16,
        q_idx_f16: *mut u16,
        d_pos: *const i32,
        d_kv_pos: *const i32,
        b: i32,
        n_idx_h: i32,
        idx_dim: i32,
        kpool: i32,
        rope_dim: i32,
        max_ctx: i32,
        rope_theta: f32,
        eps: f32,
        neox: i32,
        norm_offset: f32,
    ) -> i32;
    pub fn rad_llm_qsa_select_top(
        s: HipStream,
        q_idx_f16: *const u16,
        k_pool_cache: *const u16,
        d_pos0: *const i32,
        pos0_imm: i32,
        b: i32,
        n_idx_h: i32,
        idx_dim: i32,
        kpool: i32,
        top_k_blocks: i32,
        max_ctx: i32,
        is_tree: i32,
        out_top_blocks: *mut i32,
        out_n_sel: *mut i32,
    ) -> i32;
    pub fn rad_llm_gqa_qsa_f16(
        s: HipStream,
        q: *const f32,
        kc: *const u16,
        vc: *const u16,
        d_tree_anc: *const u64,
        top_blocks: *const i32,
        n_sel: *const i32,
        out: *mut f32,
        d_pos0: *const i32,
        pos0_imm: i32,
        b: i32,
        n_head: i32,
        n_head_kv: i32,
        dh: i32,
        max_ctx: i32,
        kpool: i32,
        top_k_blocks: i32,
        softcap: f32,
        is_tree: i32,
    ) -> i32;
    pub fn rad_llm_gqa_qsa_tq(
        s: HipStream,
        q: *const f32,
        k_tq: *const u32,
        v_tq: *const u32,
        d_tree_anc: *const u64,
        top_blocks: *const i32,
        n_sel: *const i32,
        out: *mut f32,
        d_pos0: *const i32,
        pos0_imm: i32,
        b: i32,
        n_head: i32,
        n_head_kv: i32,
        dh: i32,
        kpool: i32,
        top_k_blocks: i32,
        softcap: f32,
        bits: i32,
        is_tree: i32,
    ) -> i32;
    pub fn rad_llm_hc_streams_bf16(s: HipStream, streams: *mut f32, n_elems: i32, enable: i32) -> i32;
    pub fn rad_llm_bf16_suppress(on: i32) -> i32;
    pub fn rad_llm_nvfp4_allow_w(w: *const std::ffi::c_void);
    pub fn rad_llm_nvfp3_allow_w(w: *const std::ffi::c_void);
    pub fn rad_llm_precompute_shared_gate(s: HipStream, norm_in: *const f32, gate_w: *const f32, k: i32, b: i32);
    pub fn rad_llm_moe_iq_supported() -> i32;
    pub fn rad_llm_moe_iq_init_tables(
        iq2xxs: *const u64,
        iq2xs: *const u64,
        iq2s: *const u64,
        iq3xxs: *const u32,
        iq3s: *const u32,
        iq1s: *const u16,
        ksigns: *const u8,
        iq4nl: *const i8,
    ) -> i32;
    pub fn rad_llm_moe_gu_act_iq(
        s: HipStream,
        w_gate_exps: *const u8,
        w_up_exps: *const u8,
        x_f32: *const f32,
        d_itop: *const i32,
        act_f16: *mut core::ffi::c_void,
        n_ff: i32,
        k_dim: i32,
        topk: i32,
        b: i32,
        gate_ty: i32,
        up_ty: i32,
        act_kind: i32,
    ) -> i32;
    pub fn rad_llm_moe_dn_iq(
        s: HipStream,
        w_down_exps: *const u8,
        act_f16: *const core::ffi::c_void,
        d_itop: *const i32,
        d_wtop: *const f32,
        out_f32: *mut f32,
        n_embd: i32,
        n_ff: i32,
        topk: i32,
        b: i32,
        dn_ty: i32,
    ) -> i32;
    pub fn rad_llm_moe_gu_act_grouped_iq(
        s: HipStream,
        w_gate_exps: *const u8,
        w_up_exps: *const u8,
        x_f32: *const f32,
        d_act_exps: *const i32,
        d_exp_offsets: *const i32,
        d_exp_pairs: *const i32,
        d_n_act: *const i32,
        act_f16: *mut core::ffi::c_void,
        n_ff: i32,
        k_dim: i32,
        topk: i32,
        n_exp: i32,
        total_pairs: i32,
        gate_ty: i32,
        up_ty: i32,
        act_kind: i32,
    ) -> i32;
    pub fn rad_llm_moe_dn_grouped_iq(
        s: HipStream,
        w_down_exps: *const u8,
        act_f16: *const core::ffi::c_void,
        d_wtop: *const f32,
        d_act_exps: *const i32,
        d_exp_offsets: *const i32,
        d_exp_pairs: *const i32,
        d_n_act: *const i32,
        out_f32: *mut f32,
        n_embd: i32,
        n_ff: i32,
        topk: i32,
        n_exp: i32,
        total_pairs: i32,
        dn_ty: i32,
    ) -> i32;
    pub fn rad_llm_qsa_kmx_invalidate(kc: *const core::ffi::c_void);
    pub fn rad_llm_ple_conv_commit_multi(
        s: HipStream,
        gv_normed: *const f32,
        d_path: *const i32,
        conv_ptrs: *const *mut f32,
        offs: *const i32,
        accs: *const i32,
        hc_dim: i32,
        hist: i32,
        n_users: i32,
    ) -> i32;
    pub fn rad_llm_ple_conv_add_tree_multi(
        s: HipStream,
        gv: *const f32,
        gv_normed: *const f32,
        conv_w: *const f32,
        conv_ptrs: *const *const f32,
        offs: *const i32,
        lens: *const i32,
        d_parent: *const i32,
        streams: *mut f32,
        hc_dim: i32,
        kern: i32,
        dil: i32,
        n_users: i32,
        max_ku: i32,
    ) -> i32;
    pub fn rad_llm_qsa_prep_k_multi(
        s: HipStream,
        k_raw_in: *const f32,
        k_norm_w: *const f32,
        kr_ptrs: *const *mut u16,
        kp_ptrs: *const *mut u16,
        offs: *const i32,
        lens: *const i32,
        d_pos: *const i32,
        d_kv_pos: *const i32,
        n_users: i32,
        idx_dim: i32,
        kpool: i32,
        rope_dim: i32,
        max_ctx: i32,
        rope_theta: f32,
        eps: f32,
        neox: i32,
        norm_offset: f32,
    ) -> i32;
    pub fn rad_llm_qsa_prep_k_multi_caps(
        s: HipStream,
        k_raw_in: *const f32,
        k_norm_w: *const f32,
        kr_ptrs: *const *mut u16,
        kp_ptrs: *const *mut u16,
        offs: *const i32,
        lens: *const i32,
        caps: *const u64,
        d_pos: *const i32,
        d_kv_pos: *const i32,
        n_users: i32,
        idx_dim: i32,
        kpool: i32,
        rope_dim: i32,
        rope_theta: f32,
        eps: f32,
        neox: i32,
        norm_offset: f32,
    ) -> i32;
    pub fn rad_llm_multi_dev_ptrs_supported() -> i32;
    pub fn rad_llm_moe_defer_reduce(out_f32: *const f32, enable: i32);
    pub fn rad_llm_moe_gu_act_grouped_sh_q4_0(
        s: HipStream,
        w_gate_exps: *const u8,
        w_up_exps: *const u8,
        xq: *const core::ffi::c_void,
        d_act_exps: *const i32,
        d_exp_offsets: *const i32,
        d_exp_pairs: *const i32,
        d_n_act: *const i32,
        act_q8: *mut core::ffi::c_void,
        n_ff: i32,
        k_dim: i32,
        topk: i32,
        n_exp: i32,
        total_pairs: i32,
        act_kind: i32,
        sh_wg: *const u8,
        sh_wu: *const u8,
        sh_act_q8: *mut core::ffi::c_void,
        sh_b: i32,
    ) -> i32;
    pub fn rad_llm_moe_dn_grouped_sh_q4_0(
        s: HipStream,
        w_down_exps: *const u8,
        act_q8: *const core::ffi::c_void,
        d_wtop: *const f32,
        d_act_exps: *const i32,
        d_exp_offsets: *const i32,
        d_exp_pairs: *const i32,
        d_n_act: *const i32,
        out_f32: *mut f32,
        n_embd: i32,
        n_ff: i32,
        topk: i32,
        n_exp: i32,
        total_pairs: i32,
        sh_wd: *const u8,
        sh_act_q8: *const core::ffi::c_void,
        sh_out: *mut f32,
        sh_b: i32,
    ) -> i32;
    pub fn rad_llm_lm_head_screen_sample_multi(
        s: HipStream,
        w_exact: *const u8,
        w_fmt: i32,
        xq: *const core::ffi::c_void,
        n_vocab: i32,
        k_dim: i32,
        softcap: f32,
        row_idxs: *const i32,
        temps: *const f32,
        top_ks: *const i32,
        top_ps: *const f32,
        min_ps: *const f32,
        seeds: *const u64,
        n_rows: i32,
        d_tok_out: *mut i32,
    ) -> i32;
    pub fn rad_llm_moe_ep_mask(s: HipStream, d_itop: *mut i32, d_wtop: *mut f32, total_pairs: i32, exp_start: i32, exp_count: i32) -> i32;
    pub fn rad_llm_exl3_i8_supported() -> i32;
    pub fn rad_llm_gemm_exl3_i8(
        s: HipStream,
        w_packed: *const u8,
        x_f32: *const f32,
        y_f32: *mut f32,
        n_out: i32,
        k_dim: i32,
        b: i32,
        bits: i32,
    ) -> i32;
    pub fn rad_llm_moe_exl3_i8_gu_act_grouped(
        s: HipStream,
        w_gate_exps: *const u8,
        w_up_exps: *const u8,
        x_f32: *const f32,
        d_act_exps: *const i32,
        d_exp_offsets: *const i32,
        d_exp_pairs: *const i32,
        d_n_act: *const i32,
        act_f16: *mut core::ffi::c_void,
        n_ff: i32,
        k_dim: i32,
        topk: i32,
        n_exp: i32,
        total_pairs: i32,
        bits_g: i32,
        bits_u: i32,
        act_kind: i32,
    ) -> i32;
    pub fn rad_llm_moe_exl3_i8_dn_grouped(
        s: HipStream,
        w_down_exps: *const u8,
        act_f16: *const core::ffi::c_void,
        d_wtop: *const f32,
        d_act_exps: *const i32,
        d_exp_offsets: *const i32,
        d_exp_pairs: *const i32,
        d_n_act: *const i32,
        out_f32: *mut f32,
        n_embd: i32,
        n_ff: i32,
        topk: i32,
        n_exp: i32,
        total_pairs: i32,
        bits_d: i32,
    ) -> i32;
    pub fn rad_llm_moe_exl3_i8_fused_grouped(
        s: HipStream,
        w_gate_exps: *const u8,
        w_up_exps: *const u8,
        w_down_exps: *const u8,
        x_f32: *const f32,
        d_wtop: *const f32,
        d_act_exps: *const i32,
        d_exp_offsets: *const i32,
        d_exp_pairs: *const i32,
        d_n_act: *const i32,
        out_f32: *mut f32,
        n_embd: i32,
        n_ff: i32,
        topk: i32,
        n_exp: i32,
        total_pairs: i32,
        bits_g: i32,
        bits_u: i32,
        bits_d: i32,
        act_kind: i32,
    ) -> i32;
    pub fn rad_llm_shexp_exl3_i8(
        s: HipStream,
        w_gate: *const u8,
        w_up: *const u8,
        w_down: *const u8,
        x_f32: *const f32,
        y_f32: *mut f32,
        n_embd: i32,
        n_ff: i32,
        b: i32,
        bits_g: i32,
        bits_u: i32,
        bits_d: i32,
        act_kind: i32,
    ) -> i32;
    pub fn rad_ace_snake_beta_2d(
        s: HipStream,
        x: *const f32,
        alpha: *const f32,
        inv_beta: *const f32,
        y: *mut f32,
        c: i32,
        hw: i32,
    ) -> i32;
    pub fn rad_ace_phase_upsample_add(
        s: HipStream,
        h_up: *const f32,
        sc: *const f32,
        bias: *const f32,
        out: *mut f32,
        cout: i32,
        t: i32,
        f: i32,
        t_up: i32,
        f_up: i32,
        st: i32,
        sf: i32,
    ) -> i32;
    pub fn rad_ace_kv_repeat(
        s: HipStream,
        src: *const f32,
        dst: *mut f32,
        seq: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
    ) -> i32;
    pub fn rad_ace_reverse_rows(
        s: HipStream,
        src: *const f32,
        dst: *mut f32,
        seq: i32,
        dim: i32,
    ) -> i32;
    pub fn rad_ace_orthoinj(
        s: HipStream,
        x: *mut f32,
        write: *mut f32,
        init_state: *const f32,
        scale: *const f32,
        decay: *const f32,
        d_pos: *const i32,
        rows: i32,
        h: i32,
        max_init_rows: i32,
        ortho_eps: f32,
        use_ortho: i32,
        use_init_state: i32,
    ) -> i32;
    pub fn rad_ace_refiner_sdpa_add(
        s: HipStream,
        dst_proj: *mut f32,
        q_buf: *const f32,
        rf_key: *const f32,
        rf_val: *const f32,
        audio_start: i32,
        audio_len: i32,
        seq: i32,
        q_stride: i32,
        n_heads: i32,
        head_dim: i32,
        n_keys: i32,
        scale: f32,
        reverse: i32,
    ) -> i32;
    pub fn rad_ace_conv2d_small_cout(
        s: HipStream,
        x: *const f32,
        weight: *const f32,
        bias: *const f32,
        y: *mut f32,
        cin: i32,
        cout: i32,
        hin: i32,
        win: i32,
        kh: i32,
        kw: i32,
        pad: i32,
    ) -> i32;
    pub fn rad_ace_conv2d(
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
    pub fn rad_ace_bn_add_transpose(
        s: HipStream,
        h2: *const f32,
        sc: *const f32,
        out: *mut f32,
        t_frames: i32,
        c_2d: i32,
        f_dim: i32,
    ) -> i32;
    pub fn rad_3d_gelu(s: HipStream, x: *const f32, y: *mut f32, n: i32, approx: i32) -> i32;
    pub fn rad_3d_layernorm_adaln(
        s: HipStream,
        x: *const f32,
        gamma: *const f32,
        beta: *const f32,
        shift: *const f32,
        scale: *const f32,
        y: *mut f32,
        n_tokens: i32,
        dim: i32,
        eps: f32,
        per_token_mod: i32,
    ) -> i32;
    pub fn rad_3d_qk_rmsnorm_rope3d(
        s: HipStream,
        q: *mut f32,
        k: *mut f32,
        q_gamma: *const f32,
        k_gamma: *const f32,
        coords: *const i32,
        n_tokens: i32,
        n_heads: i32,
        dh: i32,
        eps: f32,
        rope_base: f32,
        order_norm_first: i32,
        per_head_gamma: i32,
    ) -> i32;
    pub fn rad_3d_rope2d(
        s: HipStream,
        q: *mut f32,
        k: *mut f32,
        cos_tbl: *const f32,
        sin_tbl: *const f32,
        n_tokens: i32,
        n_prefix: i32,
        n_heads: i32,
        dh: i32,
    ) -> i32;
    pub fn rad_3d_sparse_gather(
        s: HipStream,
        x: *const f32,
        nbr_idx: *const i32,
        out: *mut f32,
        n_vox: i32,
        c_in: i32,
        k_tap: i32,
    ) -> i32;
    pub fn rad_3d_sparse_conv3d(
        s: HipStream,
        x: *const f32,
        w: *const f32,
        bias: *const f32,
        nbr_idx: *const i32,
        y: *mut f32,
        n_vox: i32,
        c_in: i32,
        c_out: i32,
    ) -> i32;
    pub fn rad_3d_varlen_attn(
        s: HipStream,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *mut f32,
        fwd_idx: *const i32,
        bwd_idx: *const i32,
        cu_seqlens: *const i32,
        n_windows: i32,
        n_tokens: i32,
        n_heads: i32,
        dh: i32,
        head_offset: i32,
        head_count: i32,
    ) -> i32;
    pub fn rad_3d_conv3d_dense(
        s: HipStream,
        x: *const f32,
        w: *const f32,
        bias: *const f32,
        y: *mut f32,
        c_in: i32,
        c_out: i32,
        d: i32,
        h: i32,
        w_sp: i32,
    ) -> i32;
    pub fn rad_3d_channel_ln_silu(
        s: HipStream,
        x: *const f32,
        gamma: *const f32,
        beta: *const f32,
        y: *mut f32,
        c: i32,
        spatial: i32,
        eps: f32,
        do_silu: i32,
    ) -> i32;
    pub fn rad_3d_pixel_shuffle3d(
        s: HipStream,
        x: *const f32,
        y: *mut f32,
        c_out: i32,
        d: i32,
        h: i32,
        w_sp: i32,
    ) -> i32;
    pub fn rad_3d_strided_gated_add(
        s: HipStream,
        h: *mut f32,
        u: *const f32,
        gate_buf: *const f32,
        n_rows: i32,
        dim: i32,
        gate_stride: i32,
        gate_offset: i32,
    ) -> i32;
    pub fn rad_llm_dsv41_mhc_pre_mix(
        s: HipStream,
        streams: *const f32,
        h_coeff: *mut f32,
        hc_base: *const f32,
        hc_scale: *const f32,
        prev_pre: *const f32,
        norm_w: *const f32,
        next_pre: *mut f32,
        norm_out: *mut f32,
        d: i32,
        b: i32,
        rms_eps: f32,
        hc_eps: f32,
    ) -> i32;
    pub fn rad_llm_dsv41_mhc_sinkhorn_mix(
        s: HipStream,
        streams: *mut f32,
        branch_io: *mut f32,
        h_coeff: *const f32,
        d: i32,
        b: i32,
        sinkhorn_iters: i32,
        hc_eps: f32,
    ) -> i32;
    pub fn rad_llm_dsv41_engram_gate(
        s: HipStream,
        streams: *mut f32,
        kv: *const f32,
        gate_w: *const f32,
        d: i32,
        b: i32,
        rms_eps: f32,
    ) -> i32;
    pub fn rad_llm_dsv41_kv_prep(
        s: HipStream,
        q: *mut f32,
        kv_in: *const f32,
        kv_norm_w: *const f32,
        k_local_f16: *mut u16,
        comp_kv_in: *const f32,
        comp_gate_in: *const f32,
        comp_raw_kv_f16: *mut u16,
        comp_raw_gate_f16: *mut u16,
        comp_norm_w: *const f32,
        comp_kv_f16: *mut u16,
        n_head: i32,
        head_dim: i32,
        rope_dim: i32,
        start_pos: i32,
        b: i32,
        raw_ring: i32,
        comp_ratio: i32,
        rope_theta: f32,
        yarn_orig: i32,
        yarn_factor: f32,
        rms_eps: f32,
    ) -> i32;
    pub fn rad_llm_dsv41_mqa_attn(
        s: HipStream,
        q: *const f32,
        k_local_f16: *const u16,
        comp_kv_f16: *const u16,
        sinks: *const f32,
        out: *mut f32,
        n_head: i32,
        head_dim: i32,
        rope_dim: i32,
        start_pos: i32,
        b: i32,
        raw_ring: i32,
        swa_win: i32,
        comp_ratio: i32,
        rope_theta: f32,
        yarn_orig: i32,
        yarn_factor: f32,
        scale: f32,
    ) -> i32;
    pub fn rad_dstreamer_attn_f16(
        s: HipStream,
        q: *const f32,
        k_blk: *const f32,
        v_blk: *const f32,
        k_cache: *const u16,
        v_cache: *const u16,
        out: *mut f32,
        kv_len: i32,
        blk_len: i32,
        n_head: i32,
        n_head_kv: i32,
        dh: i32,
        max_ctx: i32,
        attn_window: i32,
    ) -> i32;
    pub fn rad_dstreamer_attn_tq(
        s: HipStream,
        q: *const f32,
        k_blk: *const f32,
        v_blk: *const f32,
        k_tq: *const u32,
        v_tq: *const u32,
        out: *mut f32,
        kv_len: i32,
        blk_len: i32,
        n_head: i32,
        n_head_kv: i32,
        dh: i32,
        max_ctx: i32,
        attn_window: i32,
        tq_bits: i32,
    ) -> i32;
    pub fn rad_dstreamer_gru_step(
        s: HipStream,
        ih: *const f32,
        hh: *const f32,
        b_ih: *const f32,
        b_hh: *const f32,
        g_in: *const f32,
        g_out: *mut f32,
        batch: i32,
        gru_hidden: i32,
    ) -> i32;
    pub fn rad_dstreamer_swiglu_split(
        s: HipStream,
        gate_up: *const f32,
        out: *mut f32,
        batch: i32,
        mlp_rank: i32,
    ) -> i32;
    pub fn rad_dstreamer_concat_f32(
        s: HipStream,
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        batch: i32,
        dim_a: i32,
        dim_b: i32,
    ) -> i32;
    pub fn rad_dstreamer_attn_f16_dpos(
        s: HipStream,
        q: *const f32,
        k_blk: *const f32,
        v_blk: *const f32,
        k_cache: *const u16,
        v_cache: *const u16,
        out: *mut f32,
        d_kv_len: *const i32,
        blk_len: i32,
        n_head: i32,
        n_head_kv: i32,
        dh: i32,
        max_ctx: i32,
        attn_window: i32,
    ) -> i32;
    pub fn rad_dstreamer_swiglu_q8(
        s: HipStream,
        gate_up: *const f32,
        out_f32: *mut f32,
        out_q8: *mut core::ffi::c_void,
        batch: i32,
        mlp_rank: i32,
    ) -> i32;
    pub fn rad_dstreamer_gru_step_split(
        s: HipStream,
        ih_slot: *const f32,
        ih_emb: *const f32,
        hh: *const f32,
        b_ih: *const f32,
        b_hh: *const f32,
        g_in: *const f32,
        g_out: *mut f32,
        batch: i32,
        gru_hidden: i32,
        has_hh: i32,
    ) -> i32;
    pub fn rad_dstreamer_shortlist_extract(
        s: HipStream,
        logits: *const f32,
        out_ids: *mut i32,
        vocab: i32,
        n_rows: i32,
        n_cand: i32,
    ) -> i32;
    pub fn rad_dstreamer_shortlist_lm_head(
        s: HipStream,
        w_q4: *const u8,
        w_bf16: *const u16,
        is_q4: i32,
        x_f32: *const f32,
        x_q8: *const core::ffi::c_void,
        cand_ids: *const i32,
        out_top_ids: *mut i32,
        out_top_vals: *mut f32,
        batch: i32,
        n_cand: i32,
        k_dim: i32,
        softcap: f32,
    ) -> i32;
    pub fn rad_jangt_gemm_f32(
        s: HipStream,
        jt_packed: *const u32,
        jt_scale: *const f32,
        jt_su: *const f32,
        jt_cs: *const f32,
        jt_ocol: *const i32,
        jt_wout: *const u16,
        x: *const f32,
        y: *mut f32,
        n: i32,
        k: i32,
        b: i32,
        bits_x2: i32,
        n_out: i32,
    ) -> i32;
    pub fn rad_jangh_gemm_f32(
        s: HipStream,
        tq2_packed: *const u32,
        tq2_scales: *const u16,
        x: *const f32,
        y: *mut f32,
        n: i32,
        k: i32,
        b: i32,
        bits: i32,
    ) -> i32;
    pub fn rad_affine_g64_gemm_f32(
        s: HipStream,
        weight: *const u32,
        scales_bf16: *const u16,
        biases_bf16: *const u16,
        x: *const f32,
        y: *mut f32,
        n: i32,
        k: i32,
        b: i32,
        bits: i32,
    ) -> i32;
}

pub mod tt_dispatch {
    use rad_tenstorrent::{
        discover_devices, probe_tp2_topology, summarize_cluster, BlackholeBoard, BlackholeEngine,
        DualBlackholeMesh, TenstorrentClusterSummary, Tp2Collectives, Tp2DraftSyncResult,
    };

    fn is_tt_env(val: &str) -> bool {
        let s = val.trim().to_ascii_lowercase();
        s == "tt" || s == "tenstorrent" || s == "blackhole" || s == "p150a"
    }

    pub fn tt_backend_active() -> bool {
        if let Ok(v) = std::env::var("RAD_BACKEND") {
            if is_tt_env(&v) {
                return true;
            }
        }
        if let Ok(v) = std::env::var("RAD_DEVICE") {
            if is_tt_env(&v) {
                return true;
            }
        }
        if std::env::var("RAD_TT_AUTO").map(|v| v == "1").unwrap_or(false) {
            return !discover_devices().is_empty();
        }
        false
    }

    pub fn tt_cluster_summary() -> TenstorrentClusterSummary {
        let devs = discover_devices();
        summarize_cluster(&devs)
    }

    pub fn tt_engine() -> BlackholeEngine {
        let devs = discover_devices();
        if let Some(first) = devs.first() {
            BlackholeEngine::on_device(first.board, first.index as i32)
        } else {
            BlackholeEngine::new(BlackholeBoard::P150a)
        }
    }

    pub fn tt_dual_mesh() -> Option<DualBlackholeMesh> {
        let devs = discover_devices();
        if devs.len() >= 2 {
            Some(DualBlackholeMesh::from_devices(
                devs[0].board,
                devs[0].index as i32,
                devs[1].index as i32,
            ))
        } else if devs.first().map(|d| d.spec.asic_count >= 2).unwrap_or(false) {
            Some(DualBlackholeMesh::from_devices(devs[0].board, 0, 1))
        } else if tt_backend_active() {
            Some(DualBlackholeMesh::p150a_pair())
        } else {
            None
        }
    }

    pub fn tt_tp2_collectives() -> Option<Tp2Collectives> {
        let devs = discover_devices();
        if devs.len() >= 2 {
            let topo = probe_tp2_topology(devs[0].index as i32, devs[1].index as i32, devs[0].board);
            Some(Tp2Collectives::new(topo))
        } else if tt_backend_active() {
            Some(Tp2Collectives::p150a_pair())
        } else {
            None
        }
    }

    pub fn dispatch_dstreamer_attn_f16(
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
    ) -> Option<Vec<f32>> {
        if !tt_backend_active() {
            return None;
        }
        let eng = tt_engine();
        Some(eng.dstreamer_attn_f16(
            q,
            k_blk,
            v_blk,
            k_cache,
            v_cache,
            kv_len,
            blk_len,
            n_head,
            n_head_kv,
            head_dim,
            max_ctx,
            attn_window,
            ring_head,
            ring_window,
        ))
    }

    pub fn dispatch_dstreamer_attn_tq(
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
    ) -> Option<Vec<f32>> {
        if !tt_backend_active() {
            return None;
        }
        let eng = tt_engine();
        Some(eng.dstreamer_attn_tq(
            q,
            k_blk,
            v_blk,
            k_tq,
            v_tq,
            kv_len,
            blk_len,
            n_head,
            n_head_kv,
            head_dim,
            max_ctx,
            attn_window,
            tq_bits,
        ))
    }

    pub fn dispatch_dstreamer_gru_step_split(
        ih_slot: &[f32],
        ih_emb: &[f32],
        hh: Option<&[f32]>,
        b_ih: Option<&[f32]>,
        b_hh: Option<&[f32]>,
        g_in: Option<&[f32]>,
        batch: usize,
        gru_hidden: usize,
    ) -> Option<Vec<f32>> {
        if !tt_backend_active() {
            return None;
        }
        let eng = tt_engine();
        Some(eng.dstreamer_gru_step_split(
            ih_slot,
            ih_emb,
            hh,
            b_ih,
            b_hh,
            g_in,
            batch,
            gru_hidden,
        ))
    }

    pub fn dispatch_dstreamer_swiglu_split(gate_up: &[f32], batch: usize, mlp_rank: usize) -> Option<Vec<f32>> {
        if !tt_backend_active() {
            return None;
        }
        Some(tt_engine().dstreamer_swiglu_split(gate_up, batch, mlp_rank))
    }

    pub fn dispatch_gdn_conv_silu(
        qkv: &[f32],
        conv_w: &[f32],
        conv_state: &mut [f32],
        conv_dim: usize,
        d_conv: usize,
        batch: usize,
    ) -> Option<Vec<f32>> {
        if !tt_backend_active() {
            return None;
        }
        Some(tt_engine().gdn_conv_silu(qkv, conv_w, conv_state, conv_dim, d_conv, batch))
    }

    pub fn dispatch_gdn_recur_norm_gate(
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
    ) -> Option<Vec<f32>> {
        if !tt_backend_active() {
            return None;
        }
        Some(tt_engine().gdn_recur_norm_gate(
            qkv_conv,
            z,
            alpha,
            beta,
            ssm_a,
            ssm_dt,
            ssm_norm,
            ssm_state,
            n_k_heads,
            n_v_heads,
            head_dim,
            batch,
            eps,
        ))
    }

    pub fn dispatch_moe_route_topk(
        logits: &[f32],
        bias: Option<&[f32]>,
        n_exp: usize,
        topk: usize,
        batch: usize,
        use_sigmoid: i32,
        norm_topk: bool,
        scale: f32,
    ) -> Option<(Vec<i32>, Vec<f32>)> {
        if !tt_backend_active() {
            return None;
        }
        Some(tt_engine().moe_route_topk(logits, bias, n_exp, topk, batch, use_sigmoid, norm_topk, scale))
    }

    pub fn dispatch_swa_softcap_attn(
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
    ) -> Option<Vec<f32>> {
        if !tt_backend_active() {
            return None;
        }
        Some(tt_engine().swa_softcap_attn(
            q,
            k,
            v,
            gate,
            seq_q,
            seq_kv,
            n_head,
            n_head_kv,
            head_dim,
            swa_window,
            is_global_nope,
            softcap,
        ))
    }

    pub fn dispatch_tp2_allreduce_sum(chip0: &mut [f32], chip1: &mut [f32]) -> bool {
        let Some(ccl) = tt_tp2_collectives() else {
            return false;
        };
        ccl.all_reduce_sum(chip0, chip1);
        true
    }

    pub fn dispatch_tp2_dstreamer_draft_sync(
        logits_chip0: &mut [f32],
        logits_chip1: &mut [f32],
        n_spec: usize,
        vocab_or_cand: usize,
    ) -> Option<Tp2DraftSyncResult> {
        let ccl = tt_tp2_collectives()?;
        Some(ccl.dstreamer_l1_draft_sync(logits_chip0, logits_chip1, n_spec, vocab_or_cand))
    }

    pub fn dispatch_dit_adaln_mrope(
        x: &[f32],
        shift: Option<&[f32]>,
        scale: Option<&[f32]>,
        gate: Option<&[f32]>,
        residual: Option<&[f32]>,
        cos_tab: Option<&[f32]>,
        sin_tab: Option<&[f32]>,
        seq: usize,
        dim: usize,
        head_dim: usize,
        norm_kind: rad_tenstorrent::DitNormKind,
        eps: f32,
    ) -> Option<Vec<f32>> {
        if !tt_backend_active() {
            return None;
        }
        Some(tt_engine().dit_adaln_mrope(
            x, shift, scale, gate, residual, cos_tab, sin_tab, seq, dim, head_dim, norm_kind, eps,
        ))
    }

    pub fn dispatch_mm_dit_attn(
        q_txt: &[f32],
        k_txt: &[f32],
        v_txt: &[f32],
        q_img: &[f32],
        k_img: &[f32],
        v_img: &[f32],
        seq_txt: usize,
        seq_img: usize,
        n_head: usize,
        dh: usize,
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        if !tt_backend_active() {
            return None;
        }
        Some(tt_engine().mm_dit_attn(q_txt, k_txt, v_txt, q_img, k_img, v_img, seq_txt, seq_img, n_head, dh))
    }

    pub fn dispatch_tp2_ring_attn(
        q0: &[f32],
        k0: &[f32],
        v0: &[f32],
        q1: &[f32],
        k1: &[f32],
        v1: &[f32],
        seq0: usize,
        seq1: usize,
        n_head: usize,
        dh: usize,
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        let mesh = tt_dual_mesh()?;
        Some(mesh.tp2_ring_attn(q0, k0, v0, q1, k1, v1, seq0, seq1, n_head, dh))
    }

    pub fn dispatch_video_dit_3d_rope_attn(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        t_len: usize,
        h_len: usize,
        w_len: usize,
        n_head: usize,
        dh: usize,
        theta_t: f32,
        theta_h: f32,
        theta_w: f32,
        factorized: bool,
    ) -> Option<Vec<f32>> {
        if !tt_backend_active() {
            return None;
        }
        Some(tt_engine().video_dit_3d_rope_attn(
            q, k, v, t_len, h_len, w_len, n_head, dh, theta_t, theta_h, theta_w, factorized,
        ))
    }

    pub fn dispatch_audio_snake(
        x: &[f32],
        alpha: &[f32],
        beta: Option<&[f32]>,
        channels: usize,
        length: usize,
    ) -> Option<Vec<f32>> {
        if !tt_backend_active() {
            return None;
        }
        Some(tt_engine().audio_snake(x, alpha, beta, channels, length))
    }

    pub fn dispatch_audio_conv1d_causal(
        x: &[f32],
        weight: &[f32],
        bias: Option<&[f32]>,
        state: Option<&mut [f32]>,
        c_in: usize,
        c_out: usize,
        length: usize,
        kernel_size: usize,
        dilation: usize,
    ) -> Option<Vec<f32>> {
        if !tt_backend_active() {
            return None;
        }
        Some(tt_engine().audio_conv1d_causal(x, weight, bias, state, c_in, c_out, length, kernel_size, dilation))
    }

    pub fn dispatch_sparse_3d_dit_attn(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        coords_xyz: &[i32],
        neighbor_mask: Option<&[i32]>,
        n_active: usize,
        n_head: usize,
        dh: usize,
        rope_theta: f32,
    ) -> Option<Vec<f32>> {
        if !tt_backend_active() {
            return None;
        }
        Some(tt_engine().sparse_3d_dit_attn(q, k, v, coords_xyz, neighbor_mask, n_active, n_head, dh, rope_theta))
    }

    pub fn dispatch_decision_bidir_pool_logits(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        attn_mask: Option<&[i32]>,
        pool_query: Option<&[f32]>,
        cls_w: &[f32],
        cls_b: Option<&[f32]>,
        seq: usize,
        n_head: usize,
        dh: usize,
        pool_mode: rad_tenstorrent::DecisionPoolMode,
        n_classes: usize,
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        if !tt_backend_active() {
            return None;
        }
        Some(tt_engine().decision_bidir_pool_logits(
            q, k, v, attn_mask, pool_query, cls_w, cls_b, seq, n_head, dh, pool_mode, n_classes,
        ))
    }
}
