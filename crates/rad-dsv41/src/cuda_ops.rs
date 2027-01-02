use core::ffi::c_void;
use rad_cuda::CudaStream;

extern "C" {
    pub fn rad_cuda_moe_init_meta();
    pub fn rad_cuda_fp4_moe_init_meta();
    pub fn rad_cuda_exl3_cublas_warmup(stream: CudaStream);
    pub fn rad_cuda_janght_warmup(aux_stream: CudaStream);
    pub fn rad_cuda_dsa_warmup();

    pub fn rad_cuda_janght_affine_embed_to_mhc_bf16(
        weight: *const c_void,
        scales: *const c_void,
        biases: *const c_void,
        tok_ids: *const i32,
        streams_bf16: *mut c_void,
        m: i32,
        d: i32,
        bits: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_affine_dequant_bf16(
        weight: *const c_void,
        scales: *const c_void,
        biases: *const c_void,
        out_bf16: *mut c_void,
        n: i32,
        k: i32,
        bits: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_affine_lm_head_f16(
        weight: *const c_void,
        scales: *const c_void,
        biases: *const c_void,
        x_f16: *const c_void,
        logits_f16: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        bits: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_affine_to_int2_g64(
        weight: *const c_void,
        scales: *const c_void,
        biases: *const c_void,
        w_q2: *mut c_void,
        s_q2: *mut c_void,
        n: i32,
        k: i32,
        bits: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_affine_to_int4_g32(
        weight: *const c_void,
        scales: *const c_void,
        biases: *const c_void,
        w_q4: *mut c_void,
        s_q4: *mut c_void,
        n: i32,
        k: i32,
        bits: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_affine_sparse_nblks_f16(
        weight: *const c_void,
        scales: *const c_void,
        biases: *const c_void,
        x_f16: *const c_void,
        logits_f16: *mut c_void,
        active_nblks: *const c_void,
        d_n_act: *const c_void,
        m: i32,
        n: i32,
        k: i32,
        bits: i32,
        max_act: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_mxfp8_swz_bytes(n: i32, k: i32) -> usize;

    pub fn rad_cuda_janght_mxfp8_swizzle_scales(
        raw_sc: *const c_void,
        swz_sc: *mut c_void,
        n: i32,
        k: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_mxfp8_to_int4_g32(
        w_fp8: *const c_void,
        w_sc: *const c_void,
        w_i4: *mut c_void,
        s_i4: *mut c_void,
        r_i4: *mut c_void,
        n: i32,
        k: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_mxfp8_gemm_f16(
        x_f16: *const c_void,
        w_fp8: *const c_void,
        w_sc_raw: *const c_void,
        w_sc_swz: *const c_void,
        w_i4: *const c_void,
        s_i4: *const c_void,
        r_i4: *const c_void,
        gate_in: *const c_void,
        y_f16: *mut c_void,
        m: i32,
        k: i32,
        n: i32,
        add_to_y: i32,
        swiglu_lim: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_mxfp8_batched_group_f16(
        x_f16: *const c_void,
        w_fp8_arr: *const *const c_void,
        w_sc_raw_arr: *const *const c_void,
        w_sc_swz_arr: *const *const c_void,
        w_i4_arr: *const *const c_void,
        s_i4_arr: *const *const c_void,
        r_i4_arr: *const *const c_void,
        scratch_f16: *mut c_void,
        y_f16: *mut c_void,
        m: i32,
        g: i32,
        k: i32,
        n: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_wo_ab_i4_f16(
        x_f16: *const c_void,
        woa_w_i4_arr: *const *const c_void,
        woa_s_i4_arr: *const *const c_void,
        woa_r_i4_arr: *const *const c_void,
        wob_w_i4: *const c_void,
        wob_s_i4: *const c_void,
        wob_r_i4: *const c_void,
        y_f16: *mut c_void,
        m: i32,
        g: i32,
        k_a: i32,
        n_a: i32,
        n_b: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_moe_forward_f16(
        x_f16: *const c_void,
        topk_ids: *const i32,
        topk_wts: *const f32,
        shared_out_f16: *const c_void,
        moe_gate_f16: *mut c_void,
        moe_act_f16: *mut c_void,
        moe_outs_f16: *mut c_void,
        y_out_f16: *mut c_void,
        m: i32,
        e: i32,
        topk: i32,
        k_gu: i32,
        i_rank: i32,
        swiglu_lim: f32,
        gu_bits_x2: i32,
        g_packed: *const c_void,
        g_scale: *const c_void,
        g_su: *const c_void,
        g_ocol: *const c_void,
        g_wout: *const c_void,
        g_nout: i32,
        u_packed: *const c_void,
        u_scale: *const c_void,
        u_ocol: *const c_void,
        u_wout: *const c_void,
        u_nout: i32,
        dn_is_jangh: i32,
        dn_param: i32,
        d_packed: *const c_void,
        d_scale: *const c_void,
        d_su: *const c_void,
        d_cs: *const c_void,
        d_ocol: *const c_void,
        d_wout: *const c_void,
        d_nout: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_dense_gemm_f16(
        x_in: *const c_void,
        w_nk: *const c_void,
        y_out: *mut c_void,
        m: i32,
        k: i32,
        n: i32,
        add_to_y: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_wht128_pre_mul_f16(
        x: *const c_void,
        suh: *const c_void,
        y: *mut c_void,
        m: i32,
        k: i32,
        scale: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_exl3_mma_f16(
        x_rot: *const c_void,
        trellis: *const c_void,
        svh: *const c_void,
        z_scratch_f32: *mut c_void,
        y: *mut c_void,
        m: i32,
        k: i32,
        n: i32,
        bits: i32,
        wht_scale: f32,
        add_to_y: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_exl3_mma_swiglu_f16(
        x_rot: *const c_void,
        trellis: *const c_void,
        svh: *const c_void,
        z_scratch_f32: *mut c_void,
        gate_in: *const c_void,
        next_suh: *const c_void,
        y: *mut c_void,
        m: i32,
        k: i32,
        n: i32,
        bits: i32,
        wht_scale: f32,
        swiglu_limit: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_exl3_moe_mma_f16(
        x_in: *const c_void,
        trellis_ptrs: *const *const c_void,
        suh_ptrs: *const *const c_void,
        svh_ptrs: *const *const c_void,
        next_suh_ptrs: *const *const c_void,
        expert_ids: *const i32,
        z_scratch_f32: *mut c_void,
        gate_in: *const c_void,
        y_out: *mut c_void,
        x_rot_scratch: *mut c_void,
        top_k: i32,
        m: i32,
        k: i32,
        n: i32,
        bits: i32,
        wht_scale: f32,
        swiglu_limit: f32,
        x_per_expert: i32,
        expert_start: i32,
        n_local_experts: i32,
        reuse_groups: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_exl3_moe_mma_w2_accum_f16(
        x_in: *const c_void,
        trellis_ptrs: *const *const c_void,
        svh_ptrs: *const *const c_void,
        expert_ids: *const i32,
        topk_weights: *const f32,
        z_scratch_f32: *mut c_void,
        y_accum: *mut c_void,
        x_rot_scratch: *mut c_void,
        top_k: i32,
        m: i32,
        k: i32,
        n: i32,
        bits: i32,
        wht_scale: f32,
        expert_start: i32,
        n_local_experts: i32,
        reuse_groups: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_exl3_moe_mma_w13_f16(
        x_in: *const c_void,
        w1_trellis_ptrs: *const *const c_void,
        w1_suh_ptrs: *const *const c_void,
        w1_svh_ptrs: *const *const c_void,
        w3_trellis_ptrs: *const *const c_void,
        w3_suh_ptrs: *const *const c_void,
        w3_svh_ptrs: *const *const c_void,
        next_suh_ptrs: *const *const c_void,
        expert_ids: *const i32,
        z_scratch_f32: *mut c_void,
        gate_scratch: *mut c_void,
        y_out: *mut c_void,
        x_rot_scratch: *mut c_void,
        top_k: i32,
        m: i32,
        k: i32,
        n: i32,
        bits1: i32,
        bits3: i32,
        wht_scale: f32,
        swiglu_limit: f32,
        expert_start: i32,
        n_local_experts: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_exl3_batched_group_mma_f16(
        x_in: *const c_void,
        trellis_ptrs: *const *const c_void,
        suh_ptrs: *const *const c_void,
        svh_ptrs: *const *const c_void,
        next_suh: *const c_void,
        z_scratch_f32: *mut c_void,
        y_out: *mut c_void,
        x_rot_scratch: *mut c_void,
        m: i32,
        g: i32,
        k: i32,
        n: i32,
        bits: i32,
        wht_scale: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_exl3_cublas_f16(
        x_in: *const c_void,
        trellis: *const c_void,
        suh: *const c_void,
        svh: *const c_void,
        w_scratch: *mut c_void,
        y_out: *mut c_void,
        m: i32,
        k: i32,
        n: i32,
        bits: i32,
        wht_scale: f32,
        apply_k_wht: i32,
        add_to_y: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_exl3_cublas_swiglu_f16(
        x_in: *const c_void,
        trellis: *const c_void,
        suh: *const c_void,
        svh: *const c_void,
        w_scratch: *mut c_void,
        gate_in: *const c_void,
        next_suh: *const c_void,
        up_scratch: *mut c_void,
        y_out: *mut c_void,
        m: i32,
        k: i32,
        n: i32,
        bits: i32,
        wht_scale: f32,
        swiglu_limit: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_exl3_batched_group_cublas_f16(
        x_in: *const c_void,
        trellis_ptrs: *const *const c_void,
        suh_ptrs: *const *const c_void,
        svh_ptrs: *const *const c_void,
        w_scratch: *mut c_void,
        y_out: *mut c_void,
        m: i32,
        g: i32,
        k: i32,
        n: i32,
        bits: i32,
        wht_scale: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_exl3_to_int4_g32(
        trellis: *const c_void,
        suh: *const c_void,
        svh: *const c_void,
        w_q4: *mut c_void,
        s_q4: *mut c_void,
        k: i32,
        n: i32,
        bits: i32,
        wht_scale: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_int4_g32_gemm_f16(
        x_in: *const c_void,
        w_q4: *const c_void,
        s_q4: *const c_void,
        y_out: *mut c_void,
        m: i32,
        k: i32,
        n: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_exl3_to_int2_g64(
        trellis: *const c_void,
        suh: *const c_void,
        svh: *const c_void,
        w_q2: *mut c_void,
        s_q2: *mut c_void,
        k: i32,
        n: i32,
        bits: i32,
        wht_scale: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_int2_g64_screen_f16(
        x_in: *const c_void,
        w_q2: *const c_void,
        s_q2: *const c_void,
        logits_out: *mut c_void,
        blk_max_scratch: *mut c_void,
        active_nblks: *mut c_void,
        d_n_act: *mut c_void,
        m: i32,
        k: i32,
        n: i32,
        top_per_m: i32,
        max_act: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_exl3_mma_sparse_nblks_f16(
        x_rot: *const c_void,
        trellis: *const c_void,
        svh: *const c_void,
        y_out: *mut c_void,
        active_nblks: *const c_void,
        d_n_act: *const c_void,
        m: i32,
        k: i32,
        n: i32,
        bits: i32,
        wht_scale: f32,
        max_act: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_fp8_ue8m0_gemm_f16(
        x_in: *const c_void,
        w_e4m3: *const c_void,
        w_e8m0: *const c_void,
        w_scratch: *mut c_void,
        y_out: *mut c_void,
        m: i32,
        k: i32,
        n: i32,
        add_to_y: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_fp8_ue8m0_swiglu_f16(
        x_in: *const c_void,
        w_e4m3: *const c_void,
        w_e8m0: *const c_void,
        w_scratch: *mut c_void,
        gate_in: *const c_void,
        next_suh: *const c_void,
        y_out: *mut c_void,
        m: i32,
        k: i32,
        n: i32,
        wht_scale: f32,
        swiglu_limit: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_fp8_ue8m0_batched_group_f16(
        x_in: *const c_void,
        w_ptrs_host: *const *const c_void,
        s_ptrs_host: *const *const c_void,
        w_scratch: *mut c_void,
        y_out: *mut c_void,
        m: i32,
        g: i32,
        k: i32,
        n: i32,
        stream: CudaStream,
    );

    #[allow(dead_code)]
    pub fn rad_cuda_fp4_ue8m0_moe_f16(
        x_in: *const c_void,
        w_ptrs: *const *const c_void,
        s_ptrs: *const *const c_void,
        expert_ids: *const i32,
        gate_in: *const c_void,
        y_out: *mut c_void,
        top_k: i32,
        m: i32,
        k: i32,
        n: i32,
        swiglu_limit: f32,
        x_per_expert: i32,
        expert_start: i32,
        n_local_experts: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_fp4_ue8m0_moe_w13_f16(
        x_in: *const c_void,
        w1_ptrs: *const *const c_void,
        s1_ptrs: *const *const c_void,
        w3_ptrs: *const *const c_void,
        s3_ptrs: *const *const c_void,
        expert_ids: *const i32,
        gate_scratch: *mut c_void,
        y_out: *mut c_void,
        top_k: i32,
        m: i32,
        k: i32,
        n: i32,
        swiglu_limit: f32,
        expert_start: i32,
        n_local_experts: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_fp4_ue8m0_moe_w2_reuse_f16(
        x_in: *const c_void,
        w_ptrs: *const *const c_void,
        s_ptrs: *const *const c_void,
        expert_ids: *const i32,
        y_out: *mut c_void,
        top_k: i32,
        m: i32,
        k: i32,
        n: i32,
        expert_start: i32,
        n_local_experts: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_rms_norm_bf16w_f16(
        x: *const c_void,
        w: *const c_void,
        y: *mut c_void,
        m: i32,
        d: i32,
        eps: f32,
        stream: CudaStream,
    );

    #[allow(dead_code)]
    pub fn rad_cuda_rms_norm_f32_bf16w_f16(
        x: *const c_void,
        w: *const c_void,
        y: *mut c_void,
        m: i32,
        d: i32,
        eps: f32,
        stream: CudaStream,
    );

    #[allow(dead_code)]
    pub fn rad_cuda_clamped_swiglu_f16(
        gate: *const c_void,
        up: *const c_void,
        out: *mut c_void,
        n: i32,
        limit: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_moe_weighted_sum_f16(
        expert_outs: *const c_void,
        weights: *const f32,
        expert_ids: *const i32,
        shared_out: *const c_void,
        dst: *mut c_void,
        m: i32,
        top_k: i32,
        d: i32,
        expert_start: i32,
        n_local_experts: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_embed_to_mhc_f16(
        table: *const c_void,
        tok_ids: *const i32,
        streams: *mut c_void,
        m: i32,
        d: i32,
        stream: CudaStream,
    );

    #[allow(dead_code)]
    pub fn rad_cuda_mhc_collapse_mean_f16(
        streams: *const c_void,
        out: *mut c_void,
        m: i32,
        d: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_kv_scatter_f16(
        k_in: *const c_void,
        v_in: *const c_void,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        m: i32,
        start_pos: i32,
        d_start_pos: *const i32,
        max_ctx: i32,
        head_dim: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_kv_norm_rope_scatter_f16(
        kv_in: *const c_void,
        norm_w: *const c_void,
        k_cache: *mut c_void,
        m: i32,
        start_pos: i32,
        d_start_pos: *const i32,
        max_ctx: i32,
        head_dim: i32,
        rope_dim: i32,
        theta: f32,
        orig_len: i32,
        eps: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_rope_yarn_f16(
        q: *mut c_void,
        k: *mut c_void,
        m: i32,
        n_q_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        rope_dim: i32,
        start_pos: i32,
        d_start_pos: *const i32,
        theta: f32,
        orig_len: i32,
        sign: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_mhc_sinkhorn_mix_f16(
        streams: *mut c_void,
        branch_out: *const c_void,
        peer_branch_out: *const c_void,
        h_coeff: *const f32,
        m: i32,
        d: i32,
        sinkhorn_iters: i32,
        eps: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_mqa_attn_sink_causal_f16(
        q: *const c_void,
        k_cache: *const c_void,
        v_cache: *const c_void,
        comp_kv: *const c_void,
        attn_sink: *const f32,
        out: *mut c_void,
        split_scratch: *mut c_void,
        m: i32,
        n_heads: i32,
        start_pos: i32,
        d_start_pos: *const i32,
        max_ctx: i32,
        raw_ring: i32,
        sliding_window: i32,
        comp_ratio: i32,
        head_dim: i32,
        scale: f32,
        rope_dim: i32,
        rope_theta: f32,
        rope_orig: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_csa2_compress_pair_f16(
        raw_kv: *const c_void,
        raw_gate: *const c_void,
        norm_w: *const c_void,
        comp_out: *mut c_void,
        c_start: i32,
        n_pairs: i32,
        d_start_pos: *const i32,
        m_tokens: i32,
        raw_ring: i32,
        head_dim: i32,
        rope_dim: i32,
        theta: f32,
        orig_len: i32,
        eps: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_rope_yarn_multi_f16(
        q: *mut c_void,
        k: *mut c_void,
        m: i32,
        n_q_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        rope_dim: i32,
        d_pos: *const i32,
        theta: f32,
        orig_len: i32,
        sign: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_kv_scatter_multi_f16(
        k_in: *const c_void,
        k_cache: *mut c_void,
        m: i32,
        d_slot_base: *const i32,
        d_pos: *const i32,
        slot_ctx: i32,
        raw_ring: i32,
        head_dim: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_kv_norm_rope_scatter_multi_f16(
        kv_in: *const c_void,
        norm_w: *const c_void,
        k_cache: *mut c_void,
        m: i32,
        d_slot_base: *const i32,
        d_pos: *const i32,
        slot_ctx: i32,
        raw_ring: i32,
        head_dim: i32,
        rope_dim: i32,
        theta: f32,
        orig_len: i32,
        eps: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_csa2_compress_pair_multi_f16(
        raw_kv: *const c_void,
        raw_gate: *const c_void,
        norm_w: *const c_void,
        comp_out: *mut c_void,
        m: i32,
        d_slot_base: *const i32,
        d_pos: *const i32,
        slot_ctx: i32,
        raw_ring: i32,
        head_dim: i32,
        rope_dim: i32,
        theta: f32,
        orig_len: i32,
        eps: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_mqa_attn_sink_causal_multi_f16(
        q: *const c_void,
        k_cache: *const c_void,
        comp_kv: *const c_void,
        attn_sink: *const f32,
        out: *mut c_void,
        m: i32,
        n_heads: i32,
        d_slot_base: *const i32,
        d_pos: *const i32,
        slot_ctx: i32,
        raw_ring: i32,
        sliding_window: i32,
        comp_ratio: i32,
        scale: f32,
        rope_dim: i32,
        rope_theta: f32,
        rope_orig: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_mqa_attn_sink_sparse_multi_f16(
        q: *const c_void,
        k_cache: *const c_void,
        comp_kv: *const c_void,
        topk_idx: *const i32,
        attn_sink: *const f32,
        out: *mut c_void,
        m: i32,
        n_heads: i32,
        d_slot_base: *const i32,
        d_pos: *const i32,
        slot_ctx: i32,
        raw_ring: i32,
        sliding_window: i32,
        comp_ratio: i32,
        topk: i32,
        scale: f32,
        rope_dim: i32,
        rope_theta: f32,
        rope_orig: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_idx_gather_comp_multi_f16(
        comp_kv: *const c_void,
        out_tmp: *mut c_void,
        d_bases: *const i32,
        d_pos: *const i32,
        m: i32,
        comp_ratio: i32,
        slot_ctx: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_idx_k_norm_rope_scatter_multi_f16(
        k_in: *const c_void,
        norm_w: *const c_void,
        k_cache: *mut c_void,
        d_bases: *const i32,
        d_pos: *const i32,
        m: i32,
        comp_ratio: i32,
        slot_ctx: i32,
        rope_dim: i32,
        theta: f32,
        orig_len: i32,
        eps: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_idx_score_topk512_multi_f16(
        q_idx: *const c_void,
        k_cache: *const c_void,
        w_idx: *const c_void,
        scores_scratch: *mut c_void,
        topk_out: *mut c_void,
        d_bases: *const i32,
        d_pos: *const i32,
        m: i32,
        slot_ctx: i32,
        comp_ratio: i32,
        topk: i32,
        stream: CudaStream,
    );

    #[allow(dead_code)]
    pub fn rad_cuda_idx_score_topk512_cand_multi_f16(
        q_idx: *const c_void,
        k_cache: *const c_void,
        w_idx: *const f32,
        scores_scratch: *mut f32,
        topk_out: *mut i32,
        cand_blks: *mut i32,
        d_bases: *const i32,
        d_pos: *const i32,
        m: i32,
        slot_ctx: i32,
        comp_ratio: i32,
        topk: i32,
        cand_mode: i32,
        cand_topk: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_gather_rows_f16(
        src: *const c_void,
        dst: *mut c_void,
        d_idx: *const i32,
        n_rows: i32,
        dim: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_mqa_attn_sink_dspark_multi_f16(
        q: *const c_void,
        k_cache: *const c_void,
        kv_blk: *const c_void,
        attn_sink: *const f32,
        out: *mut c_void,
        n_users: i32,
        blk: i32,
        n_heads: i32,
        d_slot_base: *const i32,
        d_pos0: *const i32,
        slot_ctx: i32,
        raw_ring: i32,
        sliding_window: i32,
        scale: f32,
        rope_dim: i32,
        rope_theta: f32,
        rope_shift: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_rms_norm_unit_f16(
        x: *mut c_void,
        rows: i32,
        d: i32,
        eps: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_row_logsumexp_target_f16(
        logits: *const c_void,
        target_ids: *const i32,
        out_stats: *mut c_void,
        m: i32,
        vocab_offset: i32,
        v_local: i32,
        stream: CudaStream,
    );

    #[allow(dead_code)]
    pub fn rad_cuda_markov_argmax_multi_f16(
        logits: *const c_void,
        markov_head: *const c_void,
        markov_embed: *const c_void,
        d_prev_toks: *const i32,
        blk_vals: *mut c_void,
        blk_ids: *mut c_void,
        out_vals: *mut c_void,
        out_ids: *mut c_void,
        n_users: i32,
        blk: i32,
        step_j: i32,
        vocab_local: i32,
        rank: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_markov_argmax_multi_i8_f16(
        logits: *const c_void,
        markov_head_i8: *const c_void,
        markov_scale: *const c_void,
        markov_embed: *const c_void,
        d_prev_toks: *const i32,
        blk_vals: *mut c_void,
        blk_ids: *mut c_void,
        out_vals: *mut c_void,
        out_ids: *mut c_void,
        n_users: i32,
        blk: i32,
        step_j: i32,
        vocab_local: i32,
        rank: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_markov_topk32_i8_f16(
        logits_row: *const c_void,
        markov_head_i8: *const c_void,
        markov_scale: *const c_void,
        markov_embed: *const c_void,
        prev_tok: i32,
        blk_vals: *mut c_void,
        blk_ids: *mut c_void,
        out_vals: *mut c_void,
        out_ids: *mut c_void,
        vocab_local: i32,
        rank: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_engram_gate_f32(
        streams: *mut c_void,
        kv: *const c_void,
        q_weight: *const c_void,
        k_weight: *const c_void,
        m: i32,
        d: i32,
        eps: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_engram_gate_split_f32(
        streams: *mut c_void,
        kv_lo: *const c_void,
        kv_hi: *const c_void,
        q_weight: *const c_void,
        k_weight: *const c_void,
        m: i32,
        d: i32,
        eps: f32,
        stream: CudaStream,
    );

    #[allow(dead_code)]
    pub fn rad_cuda_mtp_add_proj_to_mhc_f32(
        embed: *const c_void,
        tok_ids: *const i32,
        proj: *const c_void,
        streams: *mut c_void,
        m: i32,
        d: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_mhc_collapse_mean_to_f16(
        streams: *const c_void,
        out: *mut c_void,
        m: i32,
        d: i32,
        out_stride: i32,
        out_col_off: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_mqa_attn_sink_dspark_f16(
        q: *const c_void,
        k_ring: *const c_void,
        v_ring: *const c_void,
        kv_blk: *const c_void,
        attn_sink: *const f32,
        out: *mut c_void,
        m: i32,
        n_heads: i32,
        q0: i32,
        d_q0: *const i32,
        max_ctx: i32,
        sliding_window: i32,
        head_dim: i32,
        scale: f32,
        rope_dim: i32,
        rope_theta: f32,
        rope_shift: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_mqa_attn_sink_dspark_prefix_f16(
        q: *const c_void,
        k_ring: *const c_void,
        v_ring: *const c_void,
        kv_blk: *const c_void,
        attn_sink: *const f32,
        out: *mut c_void,
        m_q: i32,
        blk_len: i32,
        n_heads: i32,
        q0: i32,
        d_q0: *const i32,
        max_ctx: i32,
        sliding_window: i32,
        head_dim: i32,
        scale: f32,
        rope_dim: i32,
        rope_theta: f32,
        rope_shift: i32,
        causal_prefix_len: i32,
        q_off: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_moe_route_sqrtsoftplus(
        x: *const c_void,
        gate_w: *const c_void,
        gate_bias: *const c_void,
        raw_scores: *mut c_void,
        sel_scores: *mut c_void,
        topk_ids: *mut c_void,
        topk_weights: *mut c_void,
        m: i32,
        n_experts: i32,
        d: i32,
        top_k: i32,
        scaling_factor: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_moe_route_sqrtsoftplus_topp(
        x: *const c_void,
        gate_w: *const c_void,
        gate_bias: *const c_void,
        raw_scores: *mut c_void,
        sel_scores: *mut c_void,
        topk_ids: *mut c_void,
        topk_weights: *mut c_void,
        m: i32,
        n_experts: i32,
        d: i32,
        top_k: i32,
        scaling_factor: f32,
        expert_top_p: f32,
        keep_first_full: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_mhc_build_i8_from_bf16(
        hc_fn: *const c_void,
        hc_fn_i8: *mut c_void,
        hc_fn_sc: *mut c_void,
        d4: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(
        streams: *mut c_void,
        branch_out: *const c_void,
        peer_branch_out: *const c_void,
        hc_fn: *const c_void,
        hc_fn_i8: *const c_void,
        hc_fn_sc: *const c_void,
        hc_base: *const c_void,
        hc_scale: *const c_void,
        prev_pre: *const c_void,
        norm_w: *const c_void,
        h_coeff: *mut c_void,
        next_pre: *mut c_void,
        normed_out: *mut c_void,
        m: i32,
        d: i32,
        sinkhorn_iters: i32,
        rms_eps: f32,
        hc_eps: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(
        streams: *mut c_void,
        branch_out: *const c_void,
        peer_branch_out: *const c_void,
        h_coeff: *const f32,
        prev_pre: *const c_void,
        norm_w: *const c_void,
        normed_out: *mut c_void,
        m: i32,
        d: i32,
        sinkhorn_iters: i32,
        rms_eps: f32,
        hc_eps: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_mhc_coeff_proj_only(
        streams: *const c_void,
        hc_fn: *const c_void,
        hc_fn_i8: *const c_void,
        hc_fn_sc: *const c_void,
        hc_base: *const c_void,
        hc_scale: *const c_void,
        h_coeff: *mut c_void,
        next_pre: *mut c_void,
        m: i32,
        d: i32,
        rms_eps: f32,
        hc_eps: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_mhc_pre_coeff_rmsnorm(
        streams: *const c_void,
        hc_fn: *const c_void,
        hc_fn_i8: *const c_void,
        hc_fn_sc: *const c_void,
        hc_base: *const c_void,
        hc_scale: *const c_void,
        prev_pre: *const c_void,
        norm_w: *const c_void,
        h_coeff: *mut c_void,
        next_pre: *mut c_void,
        normed_out: *mut c_void,
        m: i32,
        d: i32,
        rms_eps: f32,
        hc_eps: f32,
        stream: CudaStream,
    );

    #[allow(dead_code)]
    pub fn rad_cuda_mhc_pre_mix_rmsnorm_only(
        streams: *const c_void,
        prev_pre: *const c_void,
        norm_w: *const c_void,
        normed_out: *mut c_void,
        m: i32,
        d: i32,
        rms_eps: f32,
        stream: CudaStream,
    );

    #[allow(dead_code)]
    pub fn rad_cuda_mhc_pre_and_coeff(
        streams: *const c_void,
        hc_fn: *const c_void,
        hc_fn_i8: *const c_void,
        hc_fn_sc: *const c_void,
        hc_base: *const c_void,
        hc_scale: *const c_void,
        prev_pre: *const c_void,
        h_coeff: *mut c_void,
        next_pre: *mut c_void,
        branch_in: *mut c_void,
        m: i32,
        d: i32,
        rms_eps: f32,
        hc_eps: f32,
        stream: CudaStream,
    );

    #[allow(dead_code)]
    pub fn rad_cuda_mhc_pre_mix_only(
        streams: *const c_void,
        prev_pre: *const c_void,
        branch_in: *mut c_void,
        m: i32,
        d: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_rms_norm_bf16w_wht128_f16(
        x: *const c_void,
        norm_w: *const c_void,
        suh: *const c_void,
        y_rot: *mut c_void,
        m: i32,
        d: i32,
        eps: f32,
        wht_scale: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_argmax_f16(
        logits: *const c_void,
        blk_vals: *mut c_void,
        blk_ids: *mut c_void,
        out_val: *mut c_void,
        out_id: *mut c_void,
        m: i32,
        n: i32,
        stream: CudaStream,
    );

    #[allow(dead_code)]
    pub fn rad_cuda_markov_argmax_conf_f16(
        logits_row: *const c_void,
        markov_head: *const c_void,
        markov_embed: *const c_void,
        prev_tok: i32,
        blk_vals: *mut c_void,
        blk_ids: *mut c_void,
        out_val: *mut c_void,
        out_id: *mut c_void,
        vocab_local: i32,
        rank: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_markov_argmax_conf_i8_f16(
        logits_row: *const c_void,
        markov_head_i8: *const c_void,
        markov_scale: *const c_void,
        markov_embed: *const c_void,
        prev_tok: i32,
        blk_vals: *mut c_void,
        blk_ids: *mut c_void,
        out_val: *mut c_void,
        out_id: *mut c_void,
        vocab_local: i32,
        rank: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_idx_weights_proj_f16(
        x: *const c_void,
        w: *const c_void,
        out: *mut c_void,
        m: i32,
        h: i32,
        d: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_idx_gather_comp_new_f16(
        comp_kv: *const c_void,
        out_tmp: *mut c_void,
        c_start: i32,
        n_new: i32,
        d_start_pos: *const i32,
        m_tokens: i32,
        comp_ratio: i32,
        comp_cap: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_idx_k_norm_rope_scatter_f16(
        k_in: *const c_void,
        norm_w: *const c_void,
        k_cache: *mut c_void,
        c_start: i32,
        n_new: i32,
        d_start_pos: *const i32,
        m_tokens: i32,
        comp_ratio: i32,
        comp_cap: i32,
        rope_dim: i32,
        theta: f32,
        orig_len: i32,
        eps: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_idx_score_topk512_range_f16(
        q_idx: *const c_void,
        k_cache: *const c_void,
        w_idx: *const c_void,
        scores_scratch: *mut c_void,
        topk_out: *mut c_void,
        cand_blks: *mut c_void,
        cand_mode: i32,
        cand_topk: i32,
        row_begin: i32,
        row_count: i32,
        start_pos: i32,
        d_start_pos: *const i32,
        max_ctx: i32,
        comp_ratio: i32,
        n_comp_grid: i32,
        score_stride: i32,
        topk: i32,
        stream: CudaStream,
    );

    #[allow(dead_code)]
    pub fn rad_cuda_idx_score_topk512_f16(
        q_idx: *const c_void,
        k_cache: *const c_void,
        w_idx: *const c_void,
        scores_scratch: *mut c_void,
        topk_out: *mut c_void,
        m: i32,
        start_pos: i32,
        d_start_pos: *const i32,
        max_ctx: i32,
        comp_ratio: i32,
        n_comp_grid: i32,
        score_stride: i32,
        topk: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_dspark_conf_base_streams(
        streams: *const c_void,
        pre_b: *const c_void,
        cw: *const c_void,
        out_base: *mut c_void,
        m: i32,
        d: i32,
        stream: CudaStream,
    );

    #[allow(dead_code)]
    pub fn rad_cuda_dspark_conf_base_f16(
        hid: *const c_void,
        cw: *const c_void,
        out_base: *mut c_void,
        m: i32,
        d: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_mqa_attn_sink_sparse_f16(
        q: *const c_void,
        k_cache: *const c_void,
        comp_kv: *const c_void,
        topk_idx: *const c_void,
        attn_sink: *const f32,
        out: *mut c_void,
        split_scratch: *mut c_void,
        m: i32,
        n_heads: i32,
        start_pos: i32,
        d_start_pos: *const i32,
        max_ctx: i32,
        raw_ring: i32,
        sliding_window: i32,
        topk: i32,
        scale: f32,
        rope_dim: i32,
        rope_theta: f32,
        rope_orig: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_vis_gemm_bias_bf16(
        x: *const c_void,
        w: *const c_void,
        bias: *const c_void,
        y: *mut c_void,
        m: i32,
        k: i32,
        n: i32,
        add_to_y: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_vis_rmsnorm_bf16(
        x: *const c_void,
        w: *const c_void,
        y: *mut c_void,
        m: i32,
        d: i32,
        eps: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_vis_rope2d_table(
        cos_out: *mut c_void,
        sin_out: *mut c_void,
        nh: i32,
        nw: i32,
        theta: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_vis_qkv_rope_bf16(
        qkv: *mut c_void,
        cos_tbl: *const c_void,
        sin_tbl: *const c_void,
        n: i32,
        n_heads: i32,
        head_dim: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_vis_attn_bf16(
        qkv: *const c_void,
        out: *mut c_void,
        n: i32,
        n_heads: i32,
        scale: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_vis_swiglu_bf16(
        gu: *const c_void,
        out: *mut c_void,
        n: i32,
        inter: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_vis_unfold3x3_bf16(
        x: *const c_void,
        out: *mut c_void,
        nh: i32,
        nw: i32,
        n_llm_h: i32,
        n_llm_w: i32,
        d: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_vis_gelu_bf16(
        x: *mut c_void,
        total: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_vis_build_span_bf16(
        cells_in: *const c_void,
        img_start: *const c_void,
        img_nl: *const c_void,
        img_end: *const c_void,
        span_out: *mut c_void,
        n_llm_h: i32,
        n_llm_w: i32,
        d: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_overlay_vis_mhc_bf16(
        vis_bf16: *const c_void,
        streams: *mut c_void,
        m: i32,
        d: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_l2_prefetch(ptr: *const c_void, bytes: usize, stream: CudaStream);

    pub fn rad_cuda_bf16_to_f16(src: *const c_void, dst: *mut c_void, n: usize, stream: CudaStream);

    pub fn rad_cuda_embed_bf16_to_f16(
        tbl: *const c_void,
        tids: *const i32,
        out: *mut c_void,
        m: i32,
        d: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_glm5_add_f16(
        a: *const c_void,
        b: *const c_void,
        c: *mut c_void,
        n: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_moe_gate_route_f16(
        x_in: *const c_void,
        gate_w_bf16: *const c_void,
        gate_bias_f32: *const c_void,
        raw_out: *mut f32,
        topk_ids: *mut i32,
        topk_w: *mut f32,
        m: i32,
        d: i32,
        n_exp: i32,
        topk: i32,
        scale: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_f16_gemm(
        x_f16: *const c_void,
        w_f16: *const c_void,
        y_f16: *mut c_void,
        m: i32,
        k: i32,
        n: i32,
        add_to_y: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_kda_conv_silu_f16(
        x_in: *const c_void,
        w_conv_bf16: *const c_void,
        state_f32: *mut c_void,
        x_out: *mut c_void,
        dim: i32,
        d_conv: i32,
        m_tok: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_kda_recur_norm_gate_f16(
        q_in: *const c_void,
        k_in: *const c_void,
        v_in: *const c_void,
        f_in: *const c_void,
        b_in: *const c_void,
        g_in: *const c_void,
        a_log_f32: *const c_void,
        dt_bias_f32: *const c_void,
        o_norm_bf16: *const c_void,
        ssm_state_f32: *mut c_void,
        tmp_f32: *mut c_void,
        y_out_f16: *mut c_void,
        n_heads: i32,
        head_dim: i32,
        m_tok: i32,
        gate_lower_bound: f32,
        eps: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_mla_nope_attn_f16(
        q_in: *const c_void,
        k_cache: *const c_void,
        v_cache: *const c_void,
        out: *mut c_void,
        n_heads: i32,
        head_dim: i32,
        kv_len: i32,
        q_len: i32,
        pos0: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_mhc_init_ws();

    pub fn rad_cuda_build_router_i8_swz_f16(
        w_f16: *const c_void,
        w_i8: *mut c_void,
        s_i8: *mut c_void,
        e: i32,
        k: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_moe_route_i8_tc_topp(
        x_f16: *const c_void,
        gate_w_i8: *const c_void,
        gate_s_i8: *const c_void,
        gate_bias: *const c_void,
        raw_scores: *mut c_void,
        sel_scores: *mut c_void,
        topk_ids: *mut c_void,
        topk_weights: *mut c_void,
        m: i32,
        e: i32,
        k: i32,
        top_k: i32,
        scaling_factor: f32,
        expert_top_p: f32,
        keep_first_full: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_moe_route_i8_tc_topp_prequant(
        x_f16: *const c_void,
        gate_w_i8: *const c_void,
        gate_s_i8: *const c_void,
        gate_bias: *const c_void,
        raw_scores: *mut c_void,
        sel_scores: *mut c_void,
        topk_ids: *mut c_void,
        topk_weights: *mut c_void,
        m: i32,
        e: i32,
        k: i32,
        top_k: i32,
        scaling_factor: f32,
        expert_top_p: f32,
        keep_first_full: i32,
        prequant_row_i8: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_mxfp8_dual_swiglu_f16(
        x_f16: *const c_void,
        wg_fp8: *const c_void,
        sg_raw: *const c_void,
        sg_swz: *const c_void,
        wg_i4: *const c_void,
        sg_i4: *const c_void,
        rg_i4: *const c_void,
        wu_fp8: *const c_void,
        su_raw: *const c_void,
        su_swz: *const c_void,
        wu_i4: *const c_void,
        su_i4: *const c_void,
        ru_i4: *const c_void,
        y_out_f16: *mut c_void,
        m: i32,
        k: i32,
        n: i32,
        swiglu_lim: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_mxfp8_dual_proj_f16(
        x_f16: *const c_void,
        w1_fp8: *const c_void,
        s1_raw: *const c_void,
        s1_swz: *const c_void,
        w1_i4: *const c_void,
        s1_i4: *const c_void,
        r1_i4: *const c_void,
        y1_f16: *mut c_void,
        n1: i32,
        w2_fp8: *const c_void,
        s2_raw: *const c_void,
        s2_swz: *const c_void,
        w2_i4: *const c_void,
        s2_i4: *const c_void,
        r2_i4: *const c_void,
        y2_f16: *mut c_void,
        n2: i32,
        m: i32,
        k: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_topk32_f16(
        logits: *const c_void,
        out_vals: *mut c_void,
        out_ids: *mut c_void,
        m: i32,
        n: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_mqa_attn_sink_causal_fp8_woa_f16(
        q: *const c_void,
        k_cache: *const c_void,
        comp_kv: *const c_void,
        attn_sink: *const f32,
        out_fp8_and_sc: *mut c_void,
        m: i32,
        n_heads: i32,
        start_pos: i32,
        d_start_pos: *const i32,
        max_ctx: i32,
        raw_ring: i32,
        sliding_window: i32,
        comp_ratio: i32,
        scale: f32,
        rope_dim: i32,
        rope_theta: f32,
        rope_orig: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_mqa_attn_sink_sparse_fp8_woa_f16(
        q: *const c_void,
        k_cache: *const c_void,
        comp_kv: *const c_void,
        topk_idx: *const c_void,
        attn_sink: *const f32,
        out_fp8_and_sc: *mut c_void,
        m: i32,
        n_heads: i32,
        start_pos: i32,
        d_start_pos: *const i32,
        max_ctx: i32,
        raw_ring: i32,
        sliding_window: i32,
        topk: i32,
        scale: f32,
        rope_dim: i32,
        rope_theta: f32,
        rope_orig: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_mxfp8_batched_group_prequant_f16(
        x_fp8_and_sc: *const c_void,
        w_fp8_arr: *const *const c_void,
        w_sc_swz_arr: *const *const c_void,
        y_f16: *mut c_void,
        m: i32,
        g: i32,
        k: i32,
        n: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_moe_forward_ev_f16(
        x_f16: *const c_void,
        topk_ids: *const i32,
        topk_wts: *const f32,
        shared_out_f16: *const c_void,
        moe_gate_f16: *mut c_void,
        moe_act_f16: *mut c_void,
        moe_outs_f16: *mut c_void,
        y_out_f16: *mut c_void,
        m: i32,
        e: i32,
        topk: i32,
        k_gu: i32,
        i_rank: i32,
        swiglu_lim: f32,
        gu_bits_x2: i32,
        g_packed: *const c_void,
        g_scale: *const c_void,
        g_su: *const c_void,
        g_ocol: *const c_void,
        g_wout: *const c_void,
        g_nout: i32,
        u_packed: *const c_void,
        u_scale: *const c_void,
        u_ocol: *const c_void,
        u_wout: *const c_void,
        u_nout: i32,
        dn_is_jangh: i32,
        dn_param: i32,
        d_packed: *const c_void,
        d_scale: *const c_void,
        d_su: *const c_void,
        d_cs: *const c_void,
        d_ocol: *const c_void,
        d_wout: *const c_void,
        d_nout: i32,
        wait_ev: *mut c_void,
        stream: CudaStream,
    );

    pub fn rad_cuda_mqa_attn_sink_causal_tree_f16(
        q: *const c_void,
        k_cache: *const c_void,
        comp_kv: *const c_void,
        topk_idx: *const c_void,
        attn_sink: *const f32,
        out: *mut c_void,
        m: i32,
        n_heads: i32,
        start_pos: i32,
        d_start_pos: *const i32,
        main_len: i32,
        fork_depth: i32,
        max_ctx: i32,
        raw_ring: i32,
        sliding_window: i32,
        comp_ratio: i32,
        topk: i32,
        scale: f32,
        rope_dim: i32,
        rope_theta: f32,
        rope_orig: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_idx_k_quant_scatter_f16(
        k_in: *const c_void,
        k_cache: *mut c_void,
        start_pos: i32,
        d_start_pos: *const i32,
        n_new: i32,
        comp_cap: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_rope_yarn_tree_f16(
        q: *mut c_void,
        k: *mut c_void,
        m: i32,
        n_q_heads: i32,
        n_k_heads: i32,
        head_dim: i32,
        rope_dim: i32,
        start_pos: i32,
        d_start_pos: *const i32,
        main_len: i32,
        fork_depth: i32,
        theta: f32,
        orig_len: i32,
        mscale: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_kv_copy_rows_f16(
        k_ring: *mut c_void,
        src_pos: i32,
        dst_pos: i32,
        count: i32,
        raw_ring: i32,
        head_dim: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_dspark_l0_dedup_scatter_f16(
        streams: *mut c_void,
        q: *mut c_void,
        kv_normed: *mut c_void,
        h_coeff: *mut c_void,
        pre_a: *mut c_void,
        blk: i32,
        d_hidden: i32,
        q_dim: i32,
        head_dim: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_dspark_l0_prefix_dedup_scatter_f16(
        streams: *mut c_void,
        q: *mut c_void,
        kv_normed: *mut c_void,
        h_coeff: *mut c_void,
        pre_a: *mut c_void,
        head_off: i32,
        cur_blk: i32,
        d_hidden: i32,
        q_dim: i32,
        head_dim: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_dspark_l0_dedup_multi_scatter_f16(
        streams: *mut c_void,
        q: *mut c_void,
        kv_normed: *mut c_void,
        h_coeff: *mut c_void,
        pre_a: *mut c_void,
        n_users: i32,
        blk: i32,
        d_hidden: i32,
        q_dim: i32,
        head_dim: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_engram_decode_fp8_to_f16(
        packed_fp8_sc: *const c_void,
        out_f16: *mut c_void,
        total_cols: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_markov_top2_conf_i8_f16(
        logits_row: *const c_void,
        markov_head_i8: *const c_void,
        markov_scale: *const c_void,
        markov_embed: *const c_void,
        prev_tok: i32,
        blk_vals: *mut c_void,
        blk_ids: *mut c_void,
        out_val: *mut c_void,
        out_id: *mut c_void,
        vocab_local: i32,
        rank: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_hfd_reset_slot(
        hfd_f: *mut c_void,
        hfd_b: *mut c_void,
        hfd_act: *mut c_void,
        vocab_local: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_hfd_pa_update_miss(
        hfd_f: *mut c_void,
        hfd_b: *mut c_void,
        hfd_act: *mut c_void,
        me_full: *const c_void,
        prev_tok: i32,
        target_tok: i32,
        draft_tok: i32,
        vocab_off: i32,
        vocab_local: i32,
        vocab_total: i32,
        rank: i32,
        lr_scale: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_markov_top2_conf_hfd_sp_i8_f16(
        logits_row: *const c_void,
        markov_head_i8: *const c_void,
        markov_scale: *const c_void,
        markov_embed: *const c_void,
        prev_tok: i32,
        hfd_f: *const c_void,
        hfd_b: *const c_void,
        hfd_act: *const c_void,
        sp_tok: i32,
        sp_boost: f32,
        vocab_off: i32,
        blk_vals: *mut c_void,
        blk_ids: *mut c_void,
        out_val: *mut c_void,
        out_id: *mut c_void,
        vocab_local: i32,
        rank: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_markov_argmax_multi_hfd_sp_i8_f16(
        logits: *const c_void,
        markov_head_i8: *const c_void,
        markov_scale: *const c_void,
        markov_embed: *const c_void,
        d_prev_toks: *const i32,
        hfd_f_all: *const c_void,
        hfd_b_all: *const c_void,
        hfd_act_all: *const c_void,
        d_hfd_slots: *const i32,
        d_sp_toks: *const i32,
        d_sp_boosts: *const f32,
        vocab_off: i32,
        blk_vals: *mut c_void,
        blk_ids: *mut c_void,
        out_vals: *mut c_void,
        out_ids: *mut c_void,
        n_users: i32,
        blk: i32,
        step_j: i32,
        vocab_local: i32,
        rank: i32,
        stream: CudaStream,
    );
    pub fn rad_cuda_janght_dspark_shortlist512_f16(
        weight: *const c_void,
        scales: *const c_void,
        biases: *const c_void,
        x_f16: *const c_void,
        screen_logits_f16: *const c_void,
        cand_ids: *mut c_void,
        cand_scores: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        bits: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_markov_shortlist512_top2_hfd_sp_i8_f16(
        cand_ids: *const c_void,
        cand_scores: *const c_void,
        markov_head_i8: *const c_void,
        markov_scale: *const c_void,
        markov_embed: *const c_void,
        prev_tok: i32,
        hfd_f: *const c_void,
        hfd_b: *const c_void,
        hfd_act: *const c_void,
        sp_tok: i32,
        sp_boost: f32,
        vocab_off: i32,
        out_val: *mut c_void,
        out_id: *mut c_void,
        vocab_local: i32,
        rank: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_markov_shortlist512_multi_hfd_sp_i8_f16(
        cand_ids: *const c_void,
        cand_scores: *const c_void,
        markov_head_i8: *const c_void,
        markov_scale: *const c_void,
        markov_embed: *const c_void,
        d_prev_toks: *const i32,
        hfd_f_all: *const c_void,
        hfd_b_all: *const c_void,
        hfd_act_all: *const c_void,
        d_hfd_slots: *const i32,
        d_sp_toks: *const i32,
        d_sp_boosts: *const f32,
        vocab_off: i32,
        out_vals: *mut c_void,
        out_ids: *mut c_void,
        n_users: i32,
        blk: i32,
        step_j: i32,
        vocab_local: i32,
        rank: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_markov_head_l2_f16(
        markov_head_i8: *const c_void,
        markov_scale: *const c_void,
        out_l2: *mut c_void,
        vocab_local: i32,
        rank: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_logits_top2_rows_f16(
        logits: *const c_void,
        out_top2: *mut c_void,
        m: i32,
        vocab_local: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_markov_top2_conf_cs_hfd_sp_i8_f16(
        logits_row: *const c_void,
        markov_head_i8: *const c_void,
        markov_scale: *const c_void,
        markov_head_l2: *const c_void,
        base_top2_row: *const c_void,
        markov_embed: *const c_void,
        prev_tok: i32,
        hfd_f: *const c_void,
        hfd_b: *const c_void,
        hfd_act: *const c_void,
        sp_tok: i32,
        sp_boost: f32,
        vocab_off: i32,
        blk_vals: *mut c_void,
        blk_ids: *mut c_void,
        out_val: *mut c_void,
        out_id: *mut c_void,
        vocab_local: i32,
        rank: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_markov_argmax_multi_cs_hfd_sp_i8_f16(
        logits: *const c_void,
        markov_head_i8: *const c_void,
        markov_scale: *const c_void,
        markov_head_l2: *const c_void,
        base_top2: *const c_void,
        markov_embed: *const c_void,
        d_prev_toks: *const i32,
        hfd_f_all: *const c_void,
        hfd_b_all: *const c_void,
        hfd_act_all: *const c_void,
        d_hfd_slots: *const i32,
        d_sp_toks: *const i32,
        d_sp_boosts: *const f32,
        vocab_off: i32,
        blk_vals: *mut c_void,
        blk_ids: *mut c_void,
        out_vals: *mut c_void,
        out_ids: *mut c_void,
        n_users: i32,
        blk: i32,
        step_j: i32,
        vocab_local: i32,
        rank: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_markov_shortlist512_b1_graph_step(
        cand_ids: *const c_void,
        cand_scores: *const c_void,
        markov_head_i8: *const c_void,
        markov_scale: *const c_void,
        markov_embed: *const c_void,
        hfd_f: *const c_void,
        hfd_b: *const c_void,
        hfd_act: *const c_void,
        mk_state: *mut c_void,
        sp_table: *const c_void,
        vocab_off: i32,
        out_cand: *mut c_void,
        vocab_local: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_markov_shortlist512_multi_graph_step(
        cand_ids: *const c_void,
        cand_scores: *const c_void,
        markov_head_i8: *const c_void,
        markov_scale: *const c_void,
        markov_embed: *const c_void,
        hfd_f_all: *const c_void,
        hfd_b_all: *const c_void,
        hfd_act_all: *const c_void,
        d_hfd_slots: *const i32,
        mk_state: *mut c_void,
        sp_tables: *const c_void,
        vocab_off: i32,
        out_cands: *mut c_void,
        n_users: i32,
        blk: i32,
        step_j: i32,
        vocab_local: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_markov_top2_b1_graph_step(
        logits_row: *const c_void,
        markov_head_i8: *const c_void,
        markov_scale: *const c_void,
        markov_head_l2: *const c_void,
        base_top2_row: *const c_void,
        markov_embed: *const c_void,
        hfd_f: *const c_void,
        hfd_b: *const c_void,
        hfd_act: *const c_void,
        mk_state: *mut c_void,
        sp_table: *const c_void,
        vocab_off: i32,
        blk_vals: *mut c_void,
        blk_ids: *mut c_void,
        out_cand: *mut c_void,
        vocab_local: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_markov_commit_b1_graph(
        loc_cand: *const c_void,
        peer_cand: *const c_void,
        mk_state: *mut c_void,
        step_j: i32,
        is_dist: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_markov_multi_graph_step(
        logits: *const c_void,
        markov_head_i8: *const c_void,
        markov_scale: *const c_void,
        markov_head_l2: *const c_void,
        base_top2: *const c_void,
        markov_embed: *const c_void,
        hfd_f_all: *const c_void,
        hfd_b_all: *const c_void,
        hfd_act_all: *const c_void,
        d_hfd_slots: *const i32,
        mk_state: *mut c_void,
        sp_tables: *const c_void,
        vocab_off: i32,
        blk_vals: *mut c_void,
        blk_ids: *mut c_void,
        out_cands: *mut c_void,
        n_users: i32,
        blk: i32,
        step_j: i32,
        vocab_local: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_markov_commit_multi_graph(
        loc_cands: *const c_void,
        peer_cands: *const c_void,
        mk_state: *mut c_void,
        n_users: i32,
        step_j: i32,
        is_dist: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_affine_to_int4_g32_swz(
        weight: *const c_void,
        scales: *const c_void,
        biases: *const c_void,
        w_i4: *mut c_void,
        s_i4: *mut c_void,
        d_row_err_l2: *mut c_void,
        d_row_w_l2: *mut c_void,
        n: i32,
        k: i32,
        bits: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_int4_tc_head_f16(
        x_f16: *const c_void,
        w_i4: *const c_void,
        s_i4: *const c_void,
        y_f16: *mut c_void,
        m: i32,
        k: i32,
        n: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_rms_norm_bf16w_i8_f16(
        x_f16: *const c_void,
        w_bf16: *const c_void,
        y_f16: *mut c_void,
        m: i32,
        k: i32,
        eps: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_mxfp8_dual_swiglu_prequant_i8_f16(
        wg_i4: *const c_void,
        sg_i4: *const c_void,
        rg_i4: *const c_void,
        wu_i4: *const c_void,
        su_i4: *const c_void,
        ru_i4: *const c_void,
        y_out_f16: *mut c_void,
        m: i32,
        k: i32,
        n: i32,
        swiglu_lim: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_mxfp8_dual_proj_prequant_i8_f16(
        w1_i4: *const c_void,
        s1_i4: *const c_void,
        r1_i4: *const c_void,
        y1_f16: *mut c_void,
        n1: i32,
        w2_i4: *const c_void,
        s2_i4: *const c_void,
        r2_i4: *const c_void,
        y2_f16: *mut c_void,
        n2: i32,
        m: i32,
        k: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_mxfp8_gemm_prequant_i8_f16(
        w_i4: *const c_void,
        s_i4: *const c_void,
        r_i4: *const c_void,
        gate_in: *const c_void,
        y_f16: *mut c_void,
        m: i32,
        k: i32,
        n: i32,
        add_to_y: i32,
        swiglu_lim: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_precompute_rope_cs(
        m: i32,
        start_pos: i32,
        d_start_pos: *const i32,
        d_pos: *const i32,
        rope_dim: i32,
        rope_theta: f32,
        rope_orig: i32,
        rope_sign: f32,
        slot_idx: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_wq_b_rope_prequant_i8_f16(
        w_i4: *const c_void,
        s_i4: *const c_void,
        r_i4: *const c_void,
        y_f16: *mut c_void,
        m: i32,
        k: i32,
        n: i32,
        start_pos: i32,
        d_start_pos: *const i32,
        d_pos: *const i32,
        rope_dim: i32,
        rope_theta: f32,
        rope_orig: i32,
        rope_sign: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_i8(
        streams: *mut c_void,
        branch_out: *const c_void,
        peer_branch_out: *const c_void,
        h_coeff: *const f32,
        prev_pre: *const c_void,
        norm_w: *const c_void,
        normed_out: *mut c_void,
        next_pre_rsqrt: *mut c_void,
        m: i32,
        d: i32,
        sinkhorn_iters: i32,
        rms_eps: f32,
        hc_eps: f32,
        i8_target_stream: CudaStream,
        stream: CudaStream,
    );

    pub fn rad_cuda_mhc_coeff_proj_rsqrt_ready(
        streams: *const c_void,
        hc_fn: *const c_void,
        hc_fn_i8: *const c_void,
        hc_fn_sc: *const c_void,
        hc_base: *const c_void,
        hc_scale: *const c_void,
        h_coeff: *mut c_void,
        next_pre: *mut c_void,
        m: i32,
        d: i32,
        rms_eps: f32,
        hc_eps: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_affine_cert_head_p1_f16(
        weight: *const c_void,
        scales: *const c_void,
        biases: *const c_void,
        w_i4: *const c_void,
        s_i4: *const c_void,
        x_f16: *const c_void,
        logits_f16: *mut c_void,
        d_lb: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        bits: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_affine_cert_head_p2_f16(
        weight: *const c_void,
        scales: *const c_void,
        biases: *const c_void,
        row_err_l2: *const c_void,
        row_w_l2: *const c_void,
        x_f16: *const c_void,
        logits_f16: *mut c_void,
        d_lb: *const c_void,
        d_lb_peer: *const c_void,
        m: i32,
        n: i32,
        k: i32,
        bits: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_cert_head_last_union_cnt() -> i32;

    pub fn rad_cuda_janght_cert_head_argmax_f32(
        best_val: *mut c_void,
        best_id: *mut c_void,
        m: i32,
        n: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_build_dspark_head_i2_g64(
        weight: *const c_void,
        scales: *const c_void,
        biases: *const c_void,
        out_w_i2: *mut c_void,
        out_s_i2: *mut c_void,
        n: i32,
        k: i32,
        bits: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_dspark_head_i2_shortlist512_f16(
        weight: *const c_void,
        scales: *const c_void,
        biases: *const c_void,
        w_i2: *const c_void,
        s_i2: *const c_void,
        x_f16: *const c_void,
        xq_buf: *mut c_void,
        xsc_buf: *mut c_void,
        logits_f16: *mut c_void,
        cand_ids: *mut c_void,
        cand_scores: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        bits: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_dspark_head_i2_rescore_full_f16(
        weight: *const c_void,
        scales: *const c_void,
        biases: *const c_void,
        w_i2: *const c_void,
        s_i2: *const c_void,
        x_f16: *const c_void,
        xq_buf: *mut c_void,
        xsc_buf: *mut c_void,
        logits_f16: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        bits: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_prewarm_prefill_lt(
        w_fp8: *const c_void,
        w_sc_swz: *const c_void,
        y_scratch: *mut c_void,
        m: i32,
        k: i32,
        n: i32,
        ldc: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_moe_prep_ahead_f16(
        x_f16: *const c_void,
        g_su: *const c_void,
        g_ocol: *const c_void,
        m: i32,
        topk: i32,
        k_gu: i32,
        gu_bits_x2: i32,
        g_nout: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_mxfp8_swz_n8k64_repack(
        w_raw: *const c_void,
        s_raw: *const c_void,
        w_swz: *mut c_void,
        s_swz: *mut c_void,
        n: i32,
        k: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_mxfp8_swz_gemm_f16(
        x_f16: *const c_void,
        w_swz: *const c_void,
        s_swz: *const c_void,
        gate_in: *const c_void,
        y_f16: *mut c_void,
        m: i32,
        k: i32,
        n: i32,
        add_to_y: i32,
        swiglu_lim: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_mxfp8_swz_dual_swiglu_f16(
        x_f16: *const c_void,
        wg_swz: *const c_void,
        sg_swz: *const c_void,
        wu_swz: *const c_void,
        su_swz: *const c_void,
        y_out_f16: *mut c_void,
        m: i32,
        k: i32,
        n: i32,
        swiglu_lim: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_mxfp8_swz_wo_ab_f16(
        x_f16: *const c_void,
        woa_w_swz_arr: *const *const c_void,
        woa_s_swz_arr: *const *const c_void,
        wob_w_swz: *const c_void,
        wob_s_swz: *const c_void,
        y_f16: *mut c_void,
        m: i32,
        g: i32,
        k_a: i32,
        n_a: i32,
        n_b: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_quant_f16_to_i8_blk32(
        src_f16: *const c_void,
        dst_blk32: *mut c_void,
        n_elems: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_dequant_i8_blk32_to_f16(
        src_blk32: *const c_void,
        dst_f16: *mut c_void,
        n_elems: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_moe_combine_rows_f16(
        moe_outs_f16: *const c_void,
        inv_sorted_pos: *const i32,
        topk_wts: *const f32,
        shared_out_f16: *const c_void,
        y_out_f16: *mut c_void,
        row_off: i32,
        m_rows: i32,
        k: i32,
        topk: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_moe_combine_i8_blk32_rows(
        moe_outs_f16: *const c_void,
        inv_sorted_pos: *const i32,
        topk_wts: *const f32,
        shared_out_f16: *const c_void,
        dst_i8_blk32: *mut c_void,
        row_off: i32,
        m_rows: i32,
        k: i32,
        topk: i32,
        stream: CudaStream,
    );

    #[allow(dead_code)]
    pub fn rad_cuda_janght_mxfp8_gemm_prequant_i8_rowoff_f16(
        w_i4: *const c_void,
        s_i4: *const c_void,
        r_i4: *const c_void,
        gate_in: *const c_void,
        y_f16: *mut c_void,
        row_off: i32,
        m: i32,
        k: i32,
        n: i32,
        add_to_y: i32,
        swiglu_lim: f32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_mxfp8_batched_group_prequant_slice_f16(
        x_fp8_and_sc: *const c_void,
        w_fp8_arr: *const *const c_void,
        w_sc_swz_arr: *const *const c_void,
        y_f16: *mut c_void,
        m_tot: i32,
        row_off: i32,
        m_sub: i32,
        g: i32,
        k: i32,
        n: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_set_exact_pf_mode(enabled: i32);

    pub fn rad_cuda_janght_mxfp8_gemm_reuse_slot0_f16(
        w_fp8: *const c_void,
        w_sc_swz: *const c_void,
        y_f16: *mut c_void,
        m: i32,
        k: i32,
        n: i32,
        add_to_y: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_build_head_q4q2(
        weight: *const c_void,
        scales: *const c_void,
        biases: *const c_void,
        out_col_perm: *mut c_void,
        out_w_hi4: *mut c_void,
        out_s_hi4: *mut c_void,
        out_w_lo2: *mut c_void,
        out_s_lo2: *mut c_void,
        n: i32,
        k: i32,
        bits: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_affine_q4q2_head_argmax_f16(
        weight: *const c_void,
        scales: *const c_void,
        biases: *const c_void,
        col_perm: *const c_void,
        w_hi4: *const c_void,
        s_hi4: *const c_void,
        w_lo2: *const c_void,
        s_lo2: *const c_void,
        x_f16: *const c_void,
        best_val: *mut c_void,
        best_id: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        bits: i32,
        stream: CudaStream,
    );

    pub fn rad_cuda_janght_pin_l2_stream(stream: CudaStream);

    pub fn rad_cuda_event_create() -> *mut c_void;
    pub fn rad_cuda_event_destroy(ev: *mut c_void);
    pub fn rad_cuda_event_record(ev: *mut c_void, stream: CudaStream);
    pub fn rad_cuda_stream_wait_event(stream: CudaStream, ev: *mut c_void);
}
