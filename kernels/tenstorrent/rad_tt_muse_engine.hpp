#pragma once
#include <cstdint>

enum MuseDenseSlot : int32_t {
    MUSE_SLOT_LM_HEAD = 0,
    MUSE_SLOT_ATTN_Q = 10,
    MUSE_SLOT_ATTN_GATE = 11,
    MUSE_SLOT_ATTN_K = 12,
    MUSE_SLOT_ATTN_V = 13,
    MUSE_SLOT_ATTN_O = 14,
    MUSE_SLOT_FFN_GATE = 20,
    MUSE_SLOT_FFN_UP = 21,
    MUSE_SLOT_FFN_DOWN = 22,
    MUSE_SLOT_DS_FC = 60,
    MUSE_SLOT_DS_Q = 61,
    MUSE_SLOT_DS_K = 62,
    MUSE_SLOT_DS_V = 63,
    MUSE_SLOT_DS_O = 64,
    MUSE_SLOT_DS_GATE = 65,
    MUSE_SLOT_DS_UP = 66,
    MUSE_SLOT_DS_DOWN = 67,
    MUSE_SLOT_DS_CONV_PROJ = 68,
    MUSE_SLOT_DS_SEL_PROJ = 69,
    MUSE_SLOT_DS_FFN_CONV_PROJ = 70
};

enum MuseVecSlot : int32_t {
    MUSE_VEC_OUT_NORM = 0,
    MUSE_VEC_ATTN_NORM = 10,
    MUSE_VEC_POST_ATTN_NORM = 11,
    MUSE_VEC_FFN_NORM = 12,
    MUSE_VEC_POST_FFN_NORM = 13,
    MUSE_VEC_Q_NORM = 14,
    MUSE_VEC_K_NORM = 15,
    MUSE_VEC_DS_IN_NORM = 60,
    MUSE_VEC_DS_POST_NORM = 61,
    MUSE_VEC_DS_Q_NORM = 62,
    MUSE_VEC_DS_K_NORM = 63,
    MUSE_VEC_DS_BASE_KERN = 64,
    MUSE_VEC_DS_HID_NORM = 65,
    MUSE_VEC_DS_OUT_NORM = 66,
    MUSE_VEC_DS_FFN_BASE_KERN = 67
};

extern "C" {

int64_t rad_tt_muse_create(
    int dev_id,
    int n_layers,
    int n_embd,
    int n_ff,
    int n_head,
    int n_head_kv,
    int head_dim,
    int vocab_size,
    int max_ctx,
    int swa_window,
    float rope_theta,
    float rms_eps,
    float post_norm_eps,
    float qk_scale_factor,
    float output_multiplier,
    float final_logit_softcap,
    const uint8_t* layer_is_swa,
    const uint8_t* layer_no_rope
);

int rad_tt_muse_destroy(int64_t handle);

int rad_tt_muse_upload_tok_embd(
    int64_t handle,
    const uint16_t* bf16_rows,
    int vocab,
    int n_embd
);

int rad_tt_muse_upload_dense(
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

int rad_tt_muse_upload_vec(
    int64_t handle,
    int layer_idx,
    int vec_id,
    const float* data,
    int n_elems
);

int rad_tt_muse_upload_ds_selector(
    int64_t handle,
    const uint16_t* pred_cb_bf16,
    const uint16_t* succ_cb_bf16,
    int vocab,
    int rank,
    float softcap
);

int rad_tt_muse_upload_ds_lm_head(
    int64_t handle,
    const uint16_t* w_bf16,
    const int32_t* id_map,
    int n_sub,
    int n_in,
    int fmt_bfp8
);

int rad_tt_muse_finalize(
    int64_t handle,
    int has_dstreamer,
    int ds_n_layers,
    const int* tap_layers,
    int n_taps,
    int ds_k,
    int ds_group_size,
    int ds_mask_id
);

int rad_tt_muse_set_ds_causal(int64_t handle, int causal_block);

int rad_tt_muse_set_kv_tq_bits(int64_t handle, int kv_tq_bits);

int rad_tt_muse_reset_seq(int64_t handle, int seq_id);

int rad_tt_muse_prefill(
    int64_t handle,
    int seq_id,
    const int32_t* tok_ids,
    int n_tok,
    int pos0,
    int32_t* out_first_tok
);

int rad_tt_muse_step_decode(
    int64_t handle,
    int seq_id,
    int32_t tok_id,
    int pos,
    int32_t* out_next_tok
);

int rad_tt_muse_step_decode_batch(
    int64_t handle,
    const int32_t* seq_ids,
    const int32_t* tok_ids,
    const int32_t* poss,
    int b,
    int32_t* out_next_toks
);

int rad_tt_muse_step_decode_batch_pair(
    int64_t handle,
    const int32_t* seq_ids,
    const int32_t* anchor_toks,
    const int32_t* draft_toks,
    const int32_t* pos0s,
    int n_seqs,
    int auto_commit,
    int32_t* out_anchor_preds,
    int32_t* out_draft_preds,
    int32_t* out_accepted
);

int rad_tt_muse_commit_batch_pair(
    int64_t handle,
    const int32_t* seq_ids,
    const int32_t* acc_lens,
    int n_seqs
);

int rad_tt_muse_commit_batch_spec(
    int64_t handle,
    const int32_t* seq_ids,
    const int32_t* acc_lens,
    int n_seqs
);

int rad_tt_muse_step_decode_batch_spec(
    int64_t handle,
    const int32_t* seq_ids,
    const int32_t* tok_ids,
    const int32_t* pos0s,
    const int32_t* n_toks_per_seq,
    int n_seqs,
    int32_t* out_preds
);

int rad_tt_muse_verify_tree(
    int64_t handle,
    int seq_id,
    const int32_t* tok_ids,
    const int32_t* parents,
    const int32_t* depths,
    const uint64_t* anc_masks,
    int pos0,
    int b,
    int32_t* out_preds
);

int rad_tt_muse_commit_tree(
    int64_t handle,
    int seq_id,
    const int32_t* path,
    int n_acc,
    int pos0
);

int rad_tt_muse_dstreamer_draft(
    int64_t handle,
    int seq_id,
    int32_t anchor_tok,
    int pos0,
    int k_len,
    int32_t* out_draft_toks
);

int rad_tt_muse_dstreamer_draft_tree(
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

int rad_tt_muse_dstreamer_draft_multi(
    int64_t handle,
    const int32_t* seq_ids,
    const int32_t* anchor_toks,
    const int32_t* pos0s,
    int n_seqs,
    int32_t* out_draft_toks
);

int rad_tt_muse_dstreamer_draft_multi_k(
    int64_t handle,
    const int32_t* seq_ids,
    const int32_t* anchor_toks,
    const int32_t* pos0s,
    const int32_t* k_lens,
    int n_seqs,
    int32_t* out_chains
);

int rad_tt_muse_commit_and_draft_tree(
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

}
