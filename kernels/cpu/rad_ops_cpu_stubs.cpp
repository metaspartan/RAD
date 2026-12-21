#include <cstdint>
#include <cstddef>
#include <cstring>
#ifdef _WIN32
#define RAD_API __declspec(dllexport)
#else
#define RAD_API __attribute__((visibility("default")))
#endif
extern "C" {
RAD_API int hipMemcpyPeerAsync(void* dst, int, const void* src, int, size_t n, void*) { if (n > 0) std::memcpy(dst, src, n); return 0; }
RAD_API int hipSetDeviceFlags(unsigned int) { return 0; }
RAD_API int rad_ace_bn_add_transpose() { return 1; }
RAD_API int rad_ace_conv2d() { return 1; }
RAD_API int rad_ace_conv2d_small_cout() { return 1; }
RAD_API int rad_ace_kv_repeat() { return 1; }
RAD_API int rad_ace_orthoinj() { return 1; }
RAD_API int rad_ace_phase_upsample_add() { return 1; }
RAD_API int rad_ace_refiner_sdpa_add() { return 1; }
RAD_API int rad_ace_reverse_rows() { return 1; }
RAD_API int rad_ace_snake_beta_2d() { return 1; }
RAD_API int rad_attn_b8_flash_q8_q8kv() { return 1; }
RAD_API int rad_attn_batch_gated() { return 1; }
RAD_API int rad_attn_batch_gated_flash() { return 1; }
RAD_API int rad_attn_batch_gated_flash_q8kv() { return 1; }
RAD_API int rad_attn_batch_gated_q8() { return 1; }
RAD_API int rad_attn_decode() { return 1; }
RAD_API int rad_attn_decode_gated() { return 1; }
RAD_API int rad_attn_decode_gated_q8() { return 1; }
RAD_API int rad_attn_decode_gated_q8_q8kv() { return 1; }
RAD_API int rad_attn_gate_mul() { return 1; }
RAD_API int rad_attn_multi_b8_flash_q8_q8kv() { return 1; }
RAD_API int rad_attn_multi_gated() { return 1; }
RAD_API int rad_attn_multi_gated_flash() { return 1; }
RAD_API int rad_attn_multi_gated_flash_q8() { return 1; }
RAD_API int rad_attn_multi_gated_flash_q8kv() { return 1; }
RAD_API int rad_attn_multi_gated_q8() { return 1; }
RAD_API int rad_attn_multi_gated_q8_q8kv() { return 1; }
RAD_API int rad_attn_res_mix() { return 1; }
RAD_API int rad_attn_tree() { return 1; }
RAD_API int rad_attn_uni_ex() { return 1; }
RAD_API int rad_b1_router_and_q8() { return 1; }
RAD_API int rad_dflash2_conv() { return 1; }
RAD_API int rad_dflash2_conv_add() { return 1; }
RAD_API int rad_dflash2_conv_q8() { return 1; }
RAD_API int rad_dflash2_gu_swiglu_bf16() { return 1; }
RAD_API int rad_dflash2_gu_swiglu_q8() { return 1; }
RAD_API int rad_dflash2_kv_q4() { return 1; }
RAD_API int rad_dflash2_proj_conv_add_bf16() { return 1; }
RAD_API int rad_dflash2_proj_conv_add_q4() { return 1; }
RAD_API int rad_dflash2_qkv_bf16() { return 1; }
RAD_API int rad_dflash2_qkv_q4() { return 1; }
RAD_API int rad_dflash2_rmsnorm_q8() { return 1; }
RAD_API int rad_dflash2_rmsnorm_q8_pred_multi() { return 1; }
RAD_API int rad_dflash2_rope_norm_ctx_batch() { return 1; }
RAD_API int rad_dflash2_rope_norm_ctx_batch_dpos() { return 1; }
RAD_API int rad_dflash2_rope_norm_ctx_multi() { return 1; }
RAD_API int rad_dflash2_select_path() { return 1; }
RAD_API int rad_dflash2_select_tree() { return 1; }
RAD_API int rad_dstreamer_pack_verify_meta(void*, const int* d_tree_pack, int* d_verify_meta, int pos0, int b, int is_tree) {
    if (!d_tree_pack || !d_verify_meta || b <= 0) return 1;
    const unsigned int* anc_in = reinterpret_cast<const unsigned int*>(d_tree_pack) + 100;
    for (int i = 0; i < b && i < 32; ++i) {
        int tok = d_tree_pack[4 + i];
        int par = is_tree ? d_tree_pack[36 + i] : (i - 1);
        int dep = is_tree ? d_tree_pack[68 + i] : i;
        unsigned int anc = is_tree ? anc_in[i] : ((i >= 31) ? 0xFFFFFFFFu : ((1u << (i + 1)) - 1u));
        d_verify_meta[i] = tok;
        d_verify_meta[64 + i] = pos0 + dep;
        d_verify_meta[128 + i] = pos0 + i;
        d_verify_meta[192 + i] = par;
        d_verify_meta[256 + i * 2] = (int)anc;
        d_verify_meta[256 + i * 2 + 1] = 0;
    }
    return 0;
}
RAD_API int rad_dflash2_topk16() { return 1; }
RAD_API int rad_dspark_add_bias() { return 1; }
RAD_API int rad_dspark_add_bias_multi() { return 1; }
RAD_API int rad_dspark_attn() { return 1; }
RAD_API int rad_dspark_attn_multi() { return 1; }
RAD_API int rad_dspark_attn_multi_q8() { return 1; }
RAD_API int rad_dspark_attn_q8() { return 1; }
RAD_API int rad_dspark_attn_wmma_q8() { return 1; }
RAD_API int rad_dspark_fuse() { return 1; }
RAD_API int rad_dspark_init_multi() { return 1; }
RAD_API int rad_dspark_markov_inp() { return 1; }
RAD_API int rad_dspark_markov_inp_multi() { return 1; }
RAD_API int rad_dspark_markov_update() { return 1; }
RAD_API int rad_dspark_markov_update_multi() { return 1; }
RAD_API int rad_dspark_rope_norm_ctx() { return 1; }
RAD_API int rad_dspark_rope_norm_qk() { return 1; }
RAD_API int rad_dspark_rope_norm_qk_multi() { return 1; }
RAD_API int rad_dspark_scatter_toks() { return 1; }
RAD_API int rad_dspark_swiglu() { return 1; }
RAD_API int rad_dspark_swiglu_q8() { return 1; }
RAD_API int rad_embed_q8_0_norm() { return 1; }
RAD_API int rad_embed_q8_0_norm_batch() { return 1; }
RAD_API int rad_flux_adaln_mod() { return 1; }
RAD_API int rad_flux_adaln_mod_q8() { return 1; }
RAD_API int rad_flux_bidir_attn() { return 1; }
RAD_API int rad_flux_cross_attn() { return 1; }
RAD_API int rad_flux_euler_step() { return 1; }
RAD_API int rad_flux_gated_res_add() { return 1; }
RAD_API int rad_flux_qk_norm_rope() { return 1; }
RAD_API int rad_flux_silu() { return 1; }
RAD_API int rad_flux_swiglu_split() { return 1; }
RAD_API int rad_flux_vec_op() { return 1; }
RAD_API int rad_gather_dspark_feats() { return 1; }
RAD_API int rad_gather_dspark_feats_batch() { return 1; }
RAD_API int rad_gather_dspark_feats_tree() { return 1; }
RAD_API int rad_kv_conv_qkvr_store() { return 1; }
RAD_API int rad_kv_conv_qkvr_store_b1_q8kv() { return 1; }
RAD_API int rad_kv_conv_qkvr_store_batch() { return 1; }
RAD_API int rad_kv_conv_qkvr_store_batch_snap() { return 1; }
RAD_API int rad_kv_conv_qkvr_store_batch_snap_q8kv() { return 1; }
RAD_API int rad_kv_conv_qkvr_store_ex() { return 1; }
RAD_API int rad_kv_conv_qkvr_store_multi() { return 1; }
RAD_API int rad_kv_conv_qkvr_store_multi_q8kv() { return 1; }
RAD_API int rad_kv_conv_qkvr_store_multi_snap() { return 1; }
RAD_API int rad_kv_conv_qkvr_store_multi_snap_q8kv() { return 1; }
RAD_API int rad_kv_conv_qkvr_store_tree() { return 1; }
RAD_API int rad_kv_store_f16() { return 1; }
RAD_API int rad_llm_act_mul_fwht() { return 1; }
RAD_API int rad_llm_elem_gate_mul_fwht() { return 1; }
RAD_API int rad_llm_gdn_commit_path() { return 1; }
RAD_API int rad_llm_gdn_commit_path_multi() { return 1; }
RAD_API int rad_llm_gdn_conv_silu_tree() { return 1; }
RAD_API int rad_llm_gdn_recur_chain_multi() { return 1; }
RAD_API int rad_llm_gdn_recur_norm_gate_fwht() { return 1; }
RAD_API int rad_llm_gdn_recur_tree() { return 1; }
RAD_API int rad_llm_gqa_batch_tq() { return 1; }
RAD_API int rad_llm_gqa_batch_tq_dpos() { return 1; }
RAD_API int rad_llm_gqa_decode_tq() { return 1; }
RAD_API int rad_llm_gqa_decode_tq_multi() { return 1; }
RAD_API int rad_llm_gqa_qsa_tq() { return 1; }
RAD_API int rad_llm_gqa_tree() { return 1; }
RAD_API int rad_llm_gqa_tree_dpos() { return 1; }
RAD_API int rad_llm_gu_act_q2_0_b1() { return 1; }
RAD_API int rad_llm_kv_compact_tree() { return 1; }
RAD_API int rad_llm_moe_dn_grouped_nvfp4() { return 1; }
RAD_API int rad_llm_moe_dn_nvfp4() { return 1; }
RAD_API int rad_llm_moe_gu_act_grouped_nvfp4() { return 1; }
RAD_API int rad_llm_moe_gu_act_nvfp4() { return 1; }
RAD_API int rad_llm_ple_conv_add_tree() { return 1; }
RAD_API int rad_llm_post_res_rmsnorm_fwht() { return 1; }
RAD_API int rad_llm_prepack_q2_0() { return 1; }
RAD_API int rad_llm_qkv_q2_0_b1() { return 1; }
RAD_API int rad_llm_tq_compact_tree() { return 1; }
RAD_API int rad_llm_tq_store_kv() { return 1; }
RAD_API int rad_llm_tq_store_kv_multi() { return 1; }
RAD_API int rad_loop_ctrl() { return 1; }
RAD_API int rad_loop_ctrl_1_norm() { return 1; }
RAD_API int rad_loop_ctrl_1_norm_batch() { return 1; }
RAD_API int rad_loop_ctrl_3_norm() { return 1; }
RAD_API int rad_loop_ctrl_3_norm_batch() { return 1; }
RAD_API int rad_mix_batch() { return 1; }
RAD_API int rad_mix_rmsnorm() { return 1; }
RAD_API int rad_moe_build_groups() { return 1; }
RAD_API int rad_moe_dn_conv_add_nvfp4_b1_sudot4() { return 1; }
RAD_API int rad_moe_dn_conv_add_q4_0_b1_sudot4() { return 1; }
RAD_API int rad_moe_dn_conv_res_q4_tree() { return 1; }
RAD_API int rad_moe_dn_nvfp4_batch() { return 1; }
RAD_API int rad_moe_dn_nvfp4_sudot4() { return 1; }
RAD_API int rad_moe_dn_q4_0_sudot4() { return 1; }
RAD_API int rad_moe_dn_q4_0_sudot4_nozero() { return 1; }
RAD_API int rad_moe_dn_q4_0_wmma() { return 1; }
RAD_API int rad_moe_dn_q8_0_batch() { return 1; }
RAD_API int rad_moe_down_conv_add_nvfp4() { return 1; }
RAD_API int rad_moe_down_conv_add_q8_0() { return 1; }
RAD_API int rad_moe_down_nvfp4() { return 1; }
RAD_API int rad_moe_down_q8_0() { return 1; }
RAD_API int rad_moe_gate_up_situ_nvfp4() { return 1; }
RAD_API int rad_moe_gate_up_situ_q8_0() { return 1; }
RAD_API int rad_moe_gu_nvfp4_b1_sudot4() { return 1; }
RAD_API int rad_moe_gu_nvfp4_batch() { return 1; }
RAD_API int rad_moe_gu_nvfp4_sudot4() { return 1; }
RAD_API int rad_moe_gu_q4_0_b1_sudot4() { return 1; }
RAD_API int rad_moe_gu_q4_0_b1_to_q8() { return 1; }
RAD_API int rad_moe_gu_q4_0_sudot4() { return 1; }
RAD_API int rad_moe_gu_q4_0_sudot4_to_q8() { return 1; }
RAD_API int rad_moe_gu_q4_0_wmma() { return 1; }
RAD_API int rad_moe_gu_q4_0_wmma_to_q8() { return 1; }
RAD_API int rad_moe_gu_q8_0_batch() { return 1; }
RAD_API int rad_moe_router() { return 1; }
RAD_API int rad_moe_router_and_groups() { return 1; }
RAD_API int rad_moe_router_batch() { return 1; }
RAD_API int rad_moe_router_fused() { return 1; }
RAD_API int rad_moe_router_groups_and_q8() { return 1; }
RAD_API int rad_nvfp4_to_q4_0() { return 1; }
RAD_API int rad_qkvr_post() { return 1; }
RAD_API int rad_qkvrg_gemm() { return 1; }
RAD_API int rad_qkvrg_gemm_q4_wmma() { return 1; }
RAD_API int rad_qkvrg_gemm_sudot4() { return 1; }
RAD_API int rad_qkvrg_gemv() { return 1; }
RAD_API int rad_rewind_multi_all_slots() { return 1; }
RAD_API int rad_rewind_single_all_slots() { return 1; }
RAD_API int rad_shortconv() { return 1; }
RAD_API int rad_shortconv_res_batch() { return 1; }
RAD_API int rad_shortconv_res_batch_snap() { return 1; }
RAD_API int rad_shortconv_res_batch_snap_clear() { return 1; }
RAD_API int rad_shortconv_res_multi() { return 1; }
RAD_API int rad_shortconv_res_multi_clear() { return 1; }
RAD_API int rad_shortconv_res_multi_snap() { return 1; }
RAD_API int rad_shortconv_res_multi_snap_clear() { return 1; }
RAD_API int rad_shortconv_res_tree() { return 1; }
RAD_API int rad_tree_compact_kv_slot() { return 1; }
RAD_API int rad_vae_bn_unpatchify() { return 1; }
RAD_API int rad_vae_conv2d() { return 1; }
RAD_API int rad_vae_dup_up2x_add() { return 1; }
RAD_API int rad_vae_groupnorm_silu() { return 1; }
RAD_API int rad_vae_mid_attn() { return 1; }
RAD_API int rad_vae_patchify_bn() { return 1; }
RAD_API int rad_vae_rmsnorm_silu() { return 1; }
RAD_API int rad_vae_upsample2x() { return 1; }
RAD_API int rad_wo_conv_res() { return 1; }
RAD_API int rad_wo_conv_res_q4_0_sudot4() { return 1; }
RAD_API int rad_wo_conv_res_q4_batch_snap() { return 1; }
RAD_API int rad_wo_conv_res_q4_tree() { return 1; }
RAD_API int rad_wo_conv_res_q8_tree() { return 1; }
}
