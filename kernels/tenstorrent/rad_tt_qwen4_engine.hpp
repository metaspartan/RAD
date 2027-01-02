#pragma once
#include <cstdint>

enum BhDenseSlot : int32_t {
    BH_SLOT_LM_HEAD = 0,
    BH_SLOT_OUT_HC_DOWN = 1,
    BH_SLOT_OUT_HC_UP = 2,
    BH_SLOT_HC_ATTN_DOWN = 10,
    BH_SLOT_HC_ATTN_UP = 11,
    BH_SLOT_HC_FFN_DOWN = 12,
    BH_SLOT_HC_FFN_UP = 13,
    BH_SLOT_GDN_WQKV = 20,
    BH_SLOT_GDN_WGATE = 21,
    BH_SLOT_GDN_WBA = 22,
    BH_SLOT_GDN_WO = 23,
    BH_SLOT_GQA_WQ = 30,
    BH_SLOT_GQA_WK = 31,
    BH_SLOT_GQA_WV = 32,
    BH_SLOT_GQA_WO = 33,
    BH_SLOT_GQA_IDX_Q = 34,
    BH_SLOT_GQA_IDX_K = 35,
    BH_SLOT_ROUTER = 40,
    BH_SLOT_SH_GATE = 41,
    BH_SLOT_SH_UP = 42,
    BH_SLOT_SH_DOWN = 43,
    BH_SLOT_PLE_KEY = 50,
    BH_SLOT_PLE_VAL = 51,
    BH_SLOT_DS_FC = 60,
    BH_SLOT_DS_Q = 61,
    BH_SLOT_DS_K = 62,
    BH_SLOT_DS_V = 63,
    BH_SLOT_DS_O = 64,
    BH_SLOT_DS_GATE = 65,
    BH_SLOT_DS_UP = 66,
    BH_SLOT_DS_DOWN = 67,
    BH_SLOT_DS_CONV_PROJ = 68,
    BH_SLOT_DS_SEL_PROJ = 69,
    BH_SLOT_DS_FFN_CONV_PROJ = 70
};

enum BhVecSlot : int32_t {
    BH_VEC_OUT_NORM = 0,
    BH_VEC_OUT_HC_NORM = 1,
    BH_VEC_HC_ATTN_NORM = 10,
    BH_VEC_HC_FFN_NORM = 11,
    BH_VEC_GDN_CONV_W = 20,
    BH_VEC_GDN_SSM_A = 21,
    BH_VEC_GDN_SSM_DT = 22,
    BH_VEC_GDN_SSM_NORM = 23,
    BH_VEC_GQA_Q_NORM = 30,
    BH_VEC_GQA_K_NORM = 31,
    BH_VEC_GQA_IDX_Q_NORM = 32,
    BH_VEC_GQA_IDX_K_NORM = 33,
    BH_VEC_SH_GATE_W = 40,
    BH_VEC_PLE_NORM_KEY = 50,
    BH_VEC_PLE_NORM_QUERY = 51,
    BH_VEC_PLE_NORM_CONV = 52,
    BH_VEC_PLE_CONV_W = 53,
    BH_VEC_DS_IN_NORM = 60,
    BH_VEC_DS_POST_NORM = 61,
    BH_VEC_DS_Q_NORM = 62,
    BH_VEC_DS_K_NORM = 63,
    BH_VEC_DS_BASE_KERN = 64,
    BH_VEC_DS_HID_NORM = 65,
    BH_VEC_DS_OUT_NORM = 66,
    BH_VEC_DS_FFN_BASE_KERN = 67
};

extern "C" {

int64_t rad_tt_qwen4_create(
    int dev_id,
    int n_layers,
    int n_embd,
    int hc_mult,
    int hc_low_rank,
    int n_head,
    int n_head_kv,
    int head_dim,
    int rope_dim,
    float rope_theta,
    int n_k_heads,
    int n_v_heads,
    int gdn_head_dim,
    int d_conv,
    int n_experts,
    int topk,
    int n_ff_exp,
    int n_ff_sh,
    int vocab_size,
    int max_ctx,
    float rms_eps
);

int rad_tt_qwen4_destroy(int64_t handle);

int rad_tt_qwen4_upload_tok_embd(
    int64_t handle,
    const uint16_t* bf16_rows,
    int vocab,
    int n_embd
);

int rad_tt_qwen4_upload_dense(
    int64_t handle,
    int layer_idx,
    int slot_id,
    const float* w_f32,
    const uint16_t* w_bf16,
    int n_out,
    int n_in,
    int fmt_bfp8,
    int in_l1
);

int rad_tt_qwen4_upload_vec(
    int64_t handle,
    int layer_idx,
    int vec_id,
    const float* data,
    int n_elems
);

int rad_tt_qwen4_upload_moe_expert(
    int64_t handle,
    int layer_idx,
    int exp_id,
    const float* w_gate,
    const float* w_up,
    const float* w_down,
    int n_ff,
    int n_embd
);

int rad_tt_qwen4_commit_moe_layer(int64_t handle, int layer_idx);

int rad_tt_qwen4_upload_ds_selector(
    int64_t handle,
    const uint16_t* pred_cb_bf16,
    const uint16_t* succ_cb_bf16,
    int vocab,
    int rank,
    float softcap
);

int rad_tt_qwen4_upload_ds_lm_head(
    int64_t handle,
    const uint16_t* w_bf16,
    const int32_t* id_map,
    int n_sub,
    int n_in,
    int fmt_bfp8
);

int rad_tt_qwen4_finalize(
    int64_t handle,
    int has_dstreamer,
    int ds_n_layers,
    const int* tap_layers,
    int n_taps,
    int ds_k,
    int ds_group_size,
    int ds_mask_id
);

int rad_tt_qwen4_set_ds_causal(int64_t handle, int causal_block);

int rad_tt_qwen4_set_kv_tq_bits(int64_t handle, int kv_tq_bits);

int rad_tt_qwen4_reset_seq(int64_t handle, int seq_id);

int rad_tt_qwen4_prefill(
    int64_t handle,
    int seq_id,
    const int32_t* tok_ids,
    const uint16_t* ple_emb_bf16,
    int n_tok,
    int pos0,
    int32_t* out_first_tok
);

int rad_tt_qwen4_prefill_embeds(
    int64_t handle,
    int seq_id,
    const int32_t* tok_ids,
    const uint16_t* ple_emb_bf16,
    int n_tok,
    int pos0,
    const int32_t* img_pos,
    const float* img_embeds,
    int n_img_toks,
    int32_t* out_first_tok
);

int rad_tt_qwen4_step_decode(
    int64_t handle,
    int seq_id,
    int32_t tok_id,
    int pos,
    const uint16_t* ple_emb_bf16,
    int32_t* out_next_tok
);

int rad_tt_qwen4_step_decode_batch(
    int64_t handle,
    const int32_t* seq_ids,
    const int32_t* tok_ids,
    const int32_t* poss,
    const uint16_t* ple_emb_bf16,
    int b,
    int32_t* out_next_toks
);

int rad_tt_qwen4_step_decode_batch_pair(
    int64_t handle,
    const int32_t* seq_ids,
    const int32_t* anchor_toks,
    const int32_t* draft_toks,
    const int32_t* pos0s,
    const uint16_t* ple_emb_bf16,
    int n_seqs,
    int auto_commit,
    int32_t* out_anchor_preds,
    int32_t* out_draft_preds,
    int32_t* out_accepted
);

int rad_tt_qwen4_commit_batch_pair(
    int64_t handle,
    const int32_t* seq_ids,
    const int32_t* acc_lens,
    int n_seqs
);

int rad_tt_qwen4_dstreamer_draft_multi(
    int64_t handle,
    const int32_t* seq_ids,
    const int32_t* anchor_toks,
    const int32_t* pos0s,
    int n_seqs,
    int32_t* out_draft_toks
);

int rad_tt_qwen4_verify_tree(
    int64_t handle,
    int seq_id,
    const int32_t* tok_ids,
    const int32_t* parents,
    const int32_t* depths,
    const uint64_t* anc_masks,
    const uint16_t* ple_emb_bf16,
    int pos0,
    int b,
    int32_t* out_preds
);

int rad_tt_qwen4_verify_tree_sampled(
    int64_t handle,
    int seq_id,
    const int32_t* tok_ids,
    const int32_t* parents,
    const int32_t* depths,
    const uint64_t* anc_masks,
    const uint16_t* ple_emb_bf16,
    int pos0,
    int b,
    float temp,
    int top_k,
    float top_p,
    float min_p,
    uint64_t seed,
    int32_t* out_preds
);

int rad_tt_qwen4_commit_tree(
    int64_t handle,
    int seq_id,
    const int32_t* path,
    int n_acc,
    int pos0
);

int rad_tt_qwen4_dstreamer_draft(
    int64_t handle,
    int seq_id,
    int32_t anchor_tok,
    int pos0,
    int k_len,
    int32_t* out_draft_toks
);

int rad_tt_qwen4_dstreamer_draft_tree(
    int64_t handle,
    int seq_id,
    int32_t anchor_tok,
    int pos0,
    int tree_b,
    int max_total,
    int32_t* out_toks,
    int32_t* out_parents,
    int32_t* out_depths,
    uint64_t* out_anc
);

int rad_tt_qwen4_commit_and_draft_tree(
    int64_t handle,
    int seq_id,
    const int32_t* path,
    int n_acc,
    int commit_pos0,
    int32_t anchor_tok,
    int draft_pos0,
    int tree_b,
    int max_total,
    int32_t* out_toks,
    int32_t* out_parents,
    int32_t* out_depths,
    uint64_t* out_anc
);

int rad_tt_qwen4_step_decode_batch_spec(
    int64_t handle,
    const int32_t* seq_ids,
    const int32_t* tok_ids,
    const int32_t* pos0s,
    const int32_t* k_lens,
    const uint16_t* ple_emb_bf16,
    int n_seqs,
    int auto_commit,
    int32_t* out_preds,
    int32_t* out_accepted
);

int rad_tt_qwen4_commit_batch_spec(
    int64_t handle,
    const int32_t* seq_ids,
    const int32_t* acc_lens,
    int n_seqs
);

int rad_tt_qwen4_dstreamer_draft_multi_k(
    int64_t handle,
    const int32_t* seq_ids,
    const int32_t* anchor_toks,
    const int32_t* pos0s,
    const int32_t* k_lens,
    int n_seqs,
    int32_t* out_draft_toks
);

int rad_tt_qwen4_prefix_slot_count(int64_t handle);

int rad_tt_qwen4_prefix_save(
    int64_t handle,
    int slot_id,
    int seq_id,
    int n_tok
);

int rad_tt_qwen4_prefix_restore(
    int64_t handle,
    int slot_id,
    int seq_id,
    int* out_n_tok
);

}
