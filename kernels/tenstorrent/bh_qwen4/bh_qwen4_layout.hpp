#pragma once
#include <cstdint>

constexpr uint32_t BH_N_BANKS = 8u;
constexpr uint32_t BH_BANK_PAGE = 32768u;
constexpr uint32_t BH_TILE_BF16 = 2048u;
constexpr uint32_t BH_TILE_BFP4 = 576u;
constexpr uint32_t BH_TILE_BFP8 = 1088u;
constexpr uint32_t BH_MAX_M_DEC = 32u;
constexpr uint32_t BH_MAX_M_PF = 4096u;
constexpr uint32_t BH_MAX_BUCKETS = 1280u;
constexpr uint32_t BH_MAX_EXP_GROUPS = 259u;
constexpr uint32_t BH_TOPK_MOE = 8u;
constexpr uint32_t BH_N_EXPERTS = 256u;
constexpr uint32_t BH_N_EMBD = 2048u;
constexpr uint32_t BH_HC_MULT = 4u;
constexpr uint32_t BH_HC_DIM = 8192u;
constexpr uint32_t BH_N_FF_EXP = 512u;
constexpr uint32_t BH_LMHEAD_CORES = 64u;
constexpr uint32_t BH_MM_SUB_CORES = 16u;
constexpr uint32_t BH_ROUTE_GRP_BYTES = 16u + BH_MAX_EXP_GROUPS * 16u;
constexpr uint32_t BH_ROUTE_FAST_BYTES = 16384u;
constexpr uint32_t BH_ROUTER_TOP8_PAGE = 32u * 8u * 4u;
constexpr uint32_t BH_KV_SLAB_TOKENS = 4096u;
constexpr uint32_t BH_KV_SLAB_BLKS = 128u;
constexpr uint32_t BH_MAX_KV_SLABS = 256u;
constexpr uint32_t BH_KV_PAGE_TABLE_BYTES = 4096u;
constexpr uint32_t BH_TQ3_BLK_BYTES = 3200u;
constexpr uint32_t BH_GQA_SPLITK_S = 5u;
constexpr uint32_t BH_CTRL_FLAG_MULTI_SEQ = 1u;
constexpr uint32_t BH_CTRL_FLAG_DS_END_VALID = 8u;

struct BhMultiSeqTable {
    uint32_t gdn_conv_addr[16];
    uint32_t gdn_ssm_addr[16];
    uint32_t ple_conv_addr[16];
    uint32_t pad[976];
};
static_assert(sizeof(BhMultiSeqTable) == 4096u, "multi seq table size");

struct BhCtrlHeader {
    uint32_t m_tokens;
    uint32_t pos0;
    uint32_t kv_len;
    uint32_t is_tree;
    uint32_t n_acc_prev;
    uint32_t ssm_in_slot;
    uint32_t ssm_out_slot;
    uint32_t ctrl_flags;
    int32_t tok_ids[4096];
    int32_t pos_ids[4096];
    int32_t parent[32];
    uint64_t anc_mask[32];
    int32_t prev_path[32];
    uint32_t tail_pad[8];
};

constexpr uint32_t BH_SSM_RING_SLOTS = 33u;
constexpr uint32_t BH_LM_TOP1_PAGE_BYTES = 32u * 12u;

struct BhExpGroup {
    uint16_t exp;
    uint16_t b_start;
    uint16_t b_cnt;
    uint16_t pad;
    uint32_t pad1;
    uint32_t pad2;
};

struct BhBucketMeta {
    uint16_t exp;
    uint16_t cnt;
    uint16_t tok[32];
    uint16_t wt_bf16[32];
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct BhRouteMeta {
    uint32_t n_buckets;
    uint32_t m_tokens;
    uint32_t has_shared;
    uint32_t n_exp_groups;
    BhExpGroup exp_groups[BH_MAX_EXP_GROUPS];
    BhBucketMeta buckets[BH_MAX_BUCKETS];
};

struct BhTop16Entry {
    uint32_t id;
    int32_t key;
    uint16_t val_bf16;
    uint16_t pad;
};

struct BhLmHeadOut {
    int32_t pred_toks[32];
    int32_t top16_ids[32][16];
    uint16_t top16_vals_bf16[32][16];
};

static inline int32_t bh_bf16_sort_key(uint16_t u) {
    return (u & 0x8000u) ? -static_cast<int32_t>(u & 0x7FFFu) : static_cast<int32_t>(u);
}

static inline uint32_t bh_tile_elem_off(uint32_t r, uint32_t c) {
    uint32_t face = ((r >> 4) << 1) | (c >> 4);
    return (face << 8) + ((r & 15u) << 4) + (c & 15u);
}
