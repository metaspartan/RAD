#pragma once
#include <cstdint>

constexpr uint32_t MUSE_N_BANKS = 8u;
constexpr uint32_t MUSE_BANK_PAGE = 32768u;
constexpr uint32_t MUSE_CTRL_PAGE_BYTES = 4096u;
constexpr uint32_t MUSE_CTRL_PAGES = 5u;
constexpr uint32_t MUSE_EMBD_PAGE_BYTES = 1024u;
constexpr uint32_t MUSE_TILE_BF16 = 2048u;
constexpr uint32_t MUSE_TILE_BFP4 = 576u;
constexpr uint32_t MUSE_TILE_BFP8 = 1088u;
constexpr uint32_t MUSE_MAX_M_DEC = 32u;
constexpr uint32_t MUSE_MAX_M_PF = 2048u;
constexpr uint32_t MUSE_MAX_SEQS = 16u;
constexpr uint32_t MUSE_KV_SLAB_TOKENS = 4096u;
constexpr uint32_t MUSE_KV_SLAB_BLKS = 128u;
constexpr uint32_t MUSE_MAX_KV_SLABS = 256u;
constexpr uint32_t MUSE_KV_PAGE_TABLE_BYTES = 4096u;
constexpr uint32_t MUSE_SWA_WINDOW = 2048u;
constexpr uint32_t MUSE_SWA_BLKS = 128u;
constexpr uint32_t MUSE_CTRL_FLAG_MULTI_SEQ = 1u;
constexpr uint32_t MUSE_CTRL_FLAG_PAIR = 2u;

struct MuseCtrlHeader {
    uint32_t m_tokens;
    uint32_t pos0;
    uint32_t kv_len;
    uint32_t is_tree;
    uint32_t ctrl_flags;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
    int32_t tok_ids[2048];
    int32_t pos_ids[2048];
    int32_t parent[32];
    uint64_t anc_mask[32];
    uint32_t row_seq[32];
    uint32_t row_kv_len[32];
    uint32_t tail_pad[856];
};

static_assert(sizeof(MuseCtrlHeader) == 20480u, "MuseCtrlHeader size");

struct MuseTop16Entry {
    uint32_t id;
    int32_t key;
    uint16_t val_bf16;
    uint16_t pad;
};

struct MuseLmHeadOut {
    int32_t pred_toks[32];
    int32_t top16_ids[32][16];
    uint16_t top16_vals_bf16[32][16];
};

static inline int32_t muse_bf16_sort_key(uint16_t u) {
    return (u & 0x8000u) ? -static_cast<int32_t>(u & 0x7FFFu) : static_cast<int32_t>(u);
}

static inline uint32_t muse_tile_elem_off(uint32_t r, uint32_t c) {
    uint32_t face = ((r >> 4) << 1) | (c >> 4);
    return (face << 8) + ((r & 15u) << 4) + (c & 15u);
}
