#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/common.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/activations.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

namespace {

constexpr uint32_t STREAMS = 4u;
constexpr uint32_t PAGES = 256u;

constexpr uint32_t CB_H = tt::CBIndex::c_0;
constexpr uint32_t CB_Y = tt::CBIndex::c_1;
constexpr uint32_t CB_TAKE = tt::CBIndex::c_2;
constexpr uint32_t CB_DOWN = tt::CBIndex::c_3;
constexpr uint32_t CB_INJECT = tt::CBIndex::c_4;
constexpr uint32_t CB_UP = tt::CBIndex::c_5;
constexpr uint32_t CB_SCALE = tt::CBIndex::c_6;
constexpr uint32_t CB_SHARES = tt::CBIndex::c_7;
constexpr uint32_t CB_FACTORS = tt::CBIndex::c_8;
constexpr uint32_t CB_Z = tt::CBIndex::c_9;
constexpr uint32_t CB_SAVED = tt::CBIndex::c_10;
constexpr uint32_t CB_RL = tt::CBIndex::c_11;
constexpr uint32_t CB_GSIG = tt::CBIndex::c_12;
constexpr uint32_t CB_U = tt::CBIndex::c_13;
constexpr uint32_t CB_TAKE2 = tt::CBIndex::c_14;
constexpr uint32_t CB_COL_PACK = tt::CBIndex::c_15;
constexpr uint32_t CB_NEW = tt::CBIndex::c_16;
constexpr uint32_t CB_NORMED = tt::CBIndex::c_17;
constexpr uint32_t CB_SQUARES = tt::CBIndex::c_18;
constexpr uint32_t CB_PARTS = tt::CBIndex::c_19;
constexpr uint32_t CB_INVERSE = tt::CBIndex::c_20;
constexpr uint32_t CB_MIXED = tt::CBIndex::c_21;
constexpr uint32_t CB_X = tt::CBIndex::c_22;
constexpr uint32_t CB_TAKEN = tt::CBIndex::c_23;
constexpr uint32_t CB_FRESH = tt::CBIndex::c_24;
constexpr uint32_t CB_SQ4 = tt::CBIndex::c_25;
constexpr uint32_t CB_RED1 = tt::CBIndex::c_26;
constexpr uint32_t CB_ACC4 = tt::CBIndex::c_27;

template <
    uint32_t PARTS,
    uint32_t RANK,
    uint32_t TALL,
    uint32_t WIDE,
    uint32_t HIGH,
    uint32_t UPDATE_MODE,
    uint32_t YS,
    uint32_t STORES,
    uint32_t READS,
    uint32_t TAKES,
    uint32_t HAS_SH_GATED,
    uint32_t EPS_BITS,
    uint32_t INV_D_BITS,
    uint32_t INV_M_BITS
>
struct GatedCompute {
    static constexpr bool ADDS = (UPDATE_MODE == 1u);
    static constexpr bool BEGINS = (UPDATE_MODE == 2u);
    static constexpr uint32_t SUMS = RANK + TAKES;
    static constexpr uint32_t TAKE_CNT = (HAS_SH_GATED != 0u) ? (YS - 1u) : YS;

    uint32_t places;
    uint32_t tiles_of_row;
    uint32_t mine;

    inline void finish_squares() {
        cb_push_back(CB_SQ4, STREAMS);
        cb_wait_front(CB_SQ4, STREAMS);
        cb_reserve_back(CB_SQUARES, 1u);
        reconfig_data_format<SrcOrder::Reverse>(CB_SQ4, CB_COL_PACK);
        matmul_init(CB_SQ4, CB_COL_PACK, 0u);
        tile_regs_acquire();
        for (uint32_t s = 0u; s < STREAMS; ++s) {
            matmul_tiles(CB_SQ4, CB_COL_PACK, s, s, 0u);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_SQUARES);
        pack_tile<true>(0u, CB_SQUARES, 0u);
        tile_regs_release();
        cb_push_back(CB_SQUARES, 1u);
        cb_pop_front(CB_SQ4, STREAMS);
    }

    inline void write_step() {
        if constexpr (ADDS) {
            cb_wait_front(CB_TAKE, TAKE_CNT * PAGES);
        }
        if constexpr (YS != 0u) {
            cb_wait_front(CB_Y, YS * places);
        }
        if constexpr (!BEGINS) {
            cb_wait_front(CB_H, tiles_of_row);
        }
        if constexpr (HAS_SH_GATED != 0u) {
            cb_wait_front(CB_RL, 1u);
            cb_reserve_back(CB_GSIG, 1u);
            reconfig_data_format_srca(CB_RL);
            copy_init(CB_RL);
            tile_regs_acquire();
            copy_tile(CB_RL, 0u, 0u);
            sigmoid_tile_init();
            sigmoid_tile(0u);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_GSIG);
            pack_tile<true>(0u, CB_GSIG, 0u);
            tile_regs_release();
            cb_push_back(CB_GSIG, 1u);
            cb_pop_front(CB_RL, 1u);

            cb_wait_front(CB_GSIG, 1u);
            cb_reserve_back(CB_TAKE2, PAGES);
            reconfig_data_format<SrcOrder::Regular>(CB_TAKE, CB_GSIG);
            mul_bcast_cols_init(CB_TAKE, CB_GSIG);
            tile_regs_acquire();
            mul_tiles_bcast_cols(CB_TAKE, CB_GSIG, (TAKE_CNT - 1u) * PAGES, 0u, 0u);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_TAKE2);
            pack_tile<true>(0u, CB_TAKE2, 0u);
            tile_regs_release();
            cb_push_back(CB_TAKE2, PAGES);
            cb_pop_front(CB_GSIG, 1u);
            cb_wait_front(CB_TAKE2, PAGES);
        }

        cb_reserve_back(CB_NEW, tiles_of_row);
        if constexpr (READS != 0u) {
            cb_reserve_back(CB_SQ4, STREAMS);
        }

        if constexpr (BEGINS) {
            reconfig_data_format_srca(CB_Y);
            copy_init(CB_Y);
            for (uint32_t c = 0u; c < places; ++c) {
                tile_regs_acquire();
                copy_tile(CB_Y, c, 0u);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_NEW);
                for (uint32_t s = 0u; s < STREAMS; ++s) {
                    pack_tile<true>(0u, CB_NEW, c * STREAMS + s);
                }
                tile_regs_release();
            }
            if constexpr (READS != 0u) {
                reconfig_data_format<SrcOrder::Regular>(CB_Y, CB_Y);
                mul_init(CB_Y, CB_Y);
                for (uint32_t c = 0u; c < places; ++c) {
                    tile_regs_acquire();
                    mul_tiles(CB_Y, CB_Y, c, c, 0u);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_SQ4);
                    if (c > 0u) {
                        pack_reconfig_l1_acc(1);
                    }
                    for (uint32_t s = 0u; s < STREAMS; ++s) {
                        pack_tile<true>(0u, CB_SQ4, s);
                    }
                    if (c > 0u) {
                        pack_reconfig_l1_acc(0);
                    }
                    tile_regs_release();
                }
            }
        } else if constexpr (!ADDS) {
            reconfig_data_format_srca(CB_H);
            copy_init(CB_H);
            for (uint32_t c = 0u; c < places; ++c) {
                tile_regs_acquire();
                for (uint32_t s = 0u; s < STREAMS; ++s) {
                    copy_tile(CB_H, c * STREAMS + s, s);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_NEW);
                for (uint32_t s = 0u; s < STREAMS; ++s) {
                    pack_tile<true>(s, CB_NEW, c * STREAMS + s);
                }
                tile_regs_release();
            }
            if constexpr (READS != 0u) {
                reconfig_data_format<SrcOrder::Regular>(CB_H, CB_H);
                mul_init(CB_H, CB_H);
                for (uint32_t c = 0u; c < places; ++c) {
                    tile_regs_acquire();
                    for (uint32_t s = 0u; s < STREAMS; ++s) {
                        mul_tiles(CB_H, CB_H, c * STREAMS + s, c * STREAMS + s, s);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_SQ4);
                    if (c > 0u) {
                        pack_reconfig_l1_acc(1);
                    }
                    for (uint32_t s = 0u; s < STREAMS; ++s) {
                        pack_tile<true>(s, CB_SQ4, s);
                    }
                    if (c > 0u) {
                        pack_reconfig_l1_acc(0);
                    }
                    tile_regs_release();
                }
            }
        } else {
            for (uint32_t c = 0u; c < places; ++c) {
                cb_reserve_back(CB_ACC4, STREAMS);
                reconfig_data_format_srca(CB_H);
                copy_init(CB_H);
                tile_regs_acquire();
                for (uint32_t s = 0u; s < STREAMS; ++s) {
                    copy_tile(CB_H, c * STREAMS + s, s);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_ACC4);
                for (uint32_t s = 0u; s < STREAMS; ++s) {
                    pack_tile<true>(s, CB_ACC4, s);
                }
                tile_regs_release();

                reconfig_data_format<SrcOrder::Regular>(CB_Y, CB_TAKE);
                mul_bcast_cols_init(CB_Y, CB_TAKE);
                tile_regs_acquire();
                for (uint32_t s = 0u; s < STREAMS; ++s) {
                    mul_tiles_bcast_cols(CB_Y, CB_TAKE, c, s, s);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_ACC4);
                pack_reconfig_l1_acc(1);
                for (uint32_t s = 0u; s < STREAMS; ++s) {
                    pack_tile<true>(s, CB_ACC4, s);
                }
                pack_reconfig_l1_acc(0);
                tile_regs_release();

                if constexpr (TAKE_CNT >= 2u) {
                    tile_regs_acquire();
                    for (uint32_t s = 0u; s < STREAMS; ++s) {
                        mul_tiles_bcast_cols(CB_Y, CB_TAKE, places + c, PAGES + s, s);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_l1_acc(1);
                    for (uint32_t s = 0u; s < STREAMS; ++s) {
                        pack_tile<true>(s, CB_ACC4, s);
                    }
                    pack_reconfig_l1_acc(0);
                    tile_regs_release();
                }

                if constexpr (HAS_SH_GATED != 0u) {
                    reconfig_data_format<SrcOrder::Regular>(CB_Y, CB_TAKE2);
                    mul_bcast_cols_init(CB_Y, CB_TAKE2);
                    tile_regs_acquire();
                    for (uint32_t s = 0u; s < STREAMS; ++s) {
                        mul_tiles_bcast_cols(CB_Y, CB_TAKE2, (YS - 1u) * places + c, s, s);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_l1_acc(1);
                    for (uint32_t s = 0u; s < STREAMS; ++s) {
                        pack_tile<true>(s, CB_ACC4, s);
                    }
                    pack_reconfig_l1_acc(0);
                    tile_regs_release();
                }

                cb_push_back(CB_ACC4, STREAMS);
                cb_wait_front(CB_ACC4, STREAMS);

                reconfig_data_format_srca(CB_ACC4);
                copy_init(CB_ACC4);
                tile_regs_acquire();
                for (uint32_t s = 0u; s < STREAMS; ++s) {
                    copy_tile(CB_ACC4, s, s);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_NEW);
                for (uint32_t s = 0u; s < STREAMS; ++s) {
                    pack_tile<true>(s, CB_NEW, c * STREAMS + s);
                }
                tile_regs_release();

                if constexpr (READS != 0u) {
                    reconfig_data_format<SrcOrder::Regular>(CB_ACC4, CB_ACC4);
                    mul_init(CB_ACC4, CB_ACC4);
                    tile_regs_acquire();
                    for (uint32_t s = 0u; s < STREAMS; ++s) {
                        mul_tiles(CB_ACC4, CB_ACC4, s, s, s);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_SQ4);
                    if (c > 0u) {
                        pack_reconfig_l1_acc(1);
                    }
                    for (uint32_t s = 0u; s < STREAMS; ++s) {
                        pack_tile<true>(s, CB_SQ4, s);
                    }
                    if (c > 0u) {
                        pack_reconfig_l1_acc(0);
                    }
                    tile_regs_release();
                }
                cb_pop_front(CB_ACC4, STREAMS);
            }
        }

        cb_push_back(CB_NEW, tiles_of_row);
        if constexpr (STORES != 0u && READS != 0u) {
            cb_reserve_back(CB_FRESH, 1u);
            cb_push_back(CB_FRESH, 1u);
        }
        if constexpr (HAS_SH_GATED != 0u) {
            cb_pop_front(CB_TAKE2, PAGES);
        }
        if constexpr (YS != 0u) {
            cb_pop_front(CB_Y, YS * places);
        }
        if constexpr (ADDS) {
            cb_pop_front(CB_TAKE, TAKE_CNT * PAGES);
        }
        if constexpr (!BEGINS) {
            cb_pop_front(CB_H, tiles_of_row);
        }
        if constexpr (READS != 0u) {
            finish_squares();
        }
    }

    inline void sum_shares_to_red1() {
        cb_wait_front(CB_SHARES, WIDE);
        cb_reserve_back(CB_RED1, 1u);
        reconfig_data_format<SrcOrder::Regular>(CB_SHARES, CB_SHARES);
        bool acc_en = false;
        for (uint32_t i = 0u; i + 2u <= WIDE; i += 8u) {
            uint32_t rem_pairs = (WIDE - i) >> 1;
            uint32_t n_pairs = (rem_pairs < 4u) ? rem_pairs : 4u;
            add_init(CB_SHARES, CB_SHARES);
            tile_regs_acquire();
            for (uint32_t p = 0u; p < n_pairs; ++p) {
                add_tiles(CB_SHARES, CB_SHARES, i + (p << 1), i + (p << 1) + 1u, p);
            }
            if (n_pairs > 1u) {
                add_binary_tile_init();
                if (n_pairs == 4u) {
                    add_binary_tile(0u, 1u, 0u);
                    add_binary_tile(2u, 3u, 2u);
                    add_binary_tile(0u, 2u, 0u);
                } else if (n_pairs == 3u) {
                    add_binary_tile(0u, 1u, 0u);
                    add_binary_tile(0u, 2u, 0u);
                } else {
                    add_binary_tile(0u, 1u, 0u);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_RED1);
            if (acc_en) {
                pack_reconfig_l1_acc(1);
            }
            pack_tile<true>(0u, CB_RED1, 0u);
            if (acc_en) {
                pack_reconfig_l1_acc(0);
            }
            tile_regs_release();
            acc_en = true;
        }
        if constexpr ((WIDE & 1u) != 0u) {
            reconfig_data_format_srca(CB_SHARES);
            copy_init(CB_SHARES);
            tile_regs_acquire();
            copy_tile(CB_SHARES, WIDE - 1u, 0u);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_RED1);
            if (acc_en) {
                pack_reconfig_l1_acc(1);
            }
            pack_tile<true>(0u, CB_RED1, 0u);
            if (acc_en) {
                pack_reconfig_l1_acc(0);
            }
            tile_regs_release();
        }
        cb_push_back(CB_RED1, 1u);
        cb_pop_front(CB_SHARES, WIDE);
    }

    inline void add_squares() {
        sum_shares_to_red1();
        cb_wait_front(CB_RED1, 1u);
        cb_reserve_back(CB_INVERSE, 1u);
        reconfig_data_format_srca(CB_RED1);
        copy_init(CB_RED1);
        tile_regs_acquire();
        copy_tile(CB_RED1, 0u, 0u);
        binop_with_scalar_tile_init();
        mul_unary_tile(0u, INV_D_BITS);
        add_unary_tile(0u, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0u);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_INVERSE);
        pack_tile<true>(0u, CB_INVERSE, 0u);
        tile_regs_release();
        cb_push_back(CB_INVERSE, 1u);
        cb_pop_front(CB_RED1, 1u);
    }

    inline void add_parts() {
        sum_shares_to_red1();
        cb_wait_front(CB_RED1, 1u);
        const uint32_t dst_cb = (mine <= RANK) ? CB_MIXED : CB_TAKEN;
        cb_reserve_back(dst_cb, 1u);
        reconfig_data_format_srca(CB_RED1);
        copy_init(CB_RED1);
        tile_regs_acquire();
        copy_tile(CB_RED1, 0u, 0u);
        if (mine <= RANK) {
            silu_tile_init();
            silu_tile(0u);
        } else {
            sigmoid_tile_init();
            sigmoid_tile(0u);
            binop_with_scalar_tile_init();
            mul_unary_tile(0u, 0x40000000u);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(dst_cb);
        pack_tile<true>(0u, dst_cb, 0u);
        tile_regs_release();
        cb_push_back(dst_cb, 1u);
        cb_pop_front(CB_RED1, 1u);
    }

    inline void norm_step() {
        cb_wait_front(CB_NEW, tiles_of_row);
        cb_wait_front(CB_FACTORS, PAGES);
        cb_reserve_back(CB_NORMED, tiles_of_row);
        reconfig_data_format<SrcOrder::Regular>(CB_NEW, CB_FACTORS);
        mul_bcast_cols_init(CB_NEW, CB_FACTORS);
        for (uint32_t c = 0u; c < places; ++c) {
            tile_regs_acquire();
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                mul_tiles_bcast_cols(CB_NEW, CB_FACTORS, c * STREAMS + s, s, s);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_NORMED);
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                pack_tile<true>(s, CB_NORMED, c * STREAMS + s);
            }
            tile_regs_release();
        }
        cb_push_back(CB_NORMED, tiles_of_row);
        cb_pop_front(CB_FACTORS, PAGES);
        if constexpr (STORES != 0u) {
            cb_wait_front(CB_SAVED, 1u);
            cb_pop_front(CB_SAVED, 1u);
        }
        cb_pop_front(CB_NEW, tiles_of_row);

        cb_wait_front(CB_NORMED, tiles_of_row);
        cb_wait_front(CB_DOWN, tiles_of_row * RANK);
        if constexpr (TAKES != 0u) {
            cb_wait_front(CB_INJECT, tiles_of_row);
        }
        cb_reserve_back(CB_PARTS, SUMS);

        reconfig_data_format<SrcOrder::Reverse>(CB_NORMED, CB_DOWN);
        matmul_block_init(CB_NORMED, CB_DOWN, false, 4u, 1u, tiles_of_row);
        for (uint32_t q = 0u; q < RANK; q += 4u) {
            tile_regs_acquire();
            for (uint32_t k = 0u; k < tiles_of_row; ++k) {
                matmul_block(CB_NORMED, CB_DOWN, k, k * RANK + q, 0u, false, 4u, 1u, tiles_of_row);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_PARTS);
            for (uint32_t j = 0u; j < 4u; ++j) {
                pack_tile<true>(j, CB_PARTS, q + j);
            }
            tile_regs_release();
        }

        if constexpr (TAKES != 0u) {
            reconfig_data_format<SrcOrder::Reverse>(CB_NORMED, CB_INJECT);
            matmul_block_init(CB_NORMED, CB_INJECT, false, 1u, 1u, tiles_of_row);
            tile_regs_acquire();
            for (uint32_t k = 0u; k < tiles_of_row; ++k) {
                matmul_block(CB_NORMED, CB_INJECT, k, k, 0u, false, 1u, 1u, tiles_of_row);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_PARTS);
            pack_tile<true>(0u, CB_PARTS, RANK);
            tile_regs_release();
        }
        cb_push_back(CB_PARTS, SUMS);
    }

    inline void read_step() {
        cb_wait_front(CB_NORMED, tiles_of_row);
        cb_wait_front(CB_Z, RANK);
        cb_wait_front(CB_UP, tiles_of_row * RANK);
        cb_wait_front(CB_SCALE, tiles_of_row);
        cb_reserve_back(CB_X, places);

        for (uint32_t c = 0u; c < places; ++c) {
            cb_reserve_back(CB_U, STREAMS);
            reconfig_data_format<SrcOrder::Reverse>(CB_Z, CB_UP);
            matmul_block_init(CB_Z, CB_UP, false, STREAMS, 1u, RANK);
            tile_regs_acquire();
            for (uint32_t k = 0u; k < RANK; ++k) {
                matmul_block(CB_Z, CB_UP, k, c * (RANK * STREAMS) + k * STREAMS, 0u, false, STREAMS, 1u, RANK);
            }
            sigmoid_tile_init();
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                sigmoid_tile(s);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_U);
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                pack_tile<true>(s, CB_U, s);
            }
            tile_regs_release();
            cb_push_back(CB_U, STREAMS);

            cb_reserve_back(CB_SQ4, STREAMS);
            reconfig_data_format<SrcOrder::Regular>(CB_NORMED, CB_SCALE);
            mul_init(CB_NORMED, CB_SCALE);
            tile_regs_acquire();
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                mul_tiles(CB_NORMED, CB_SCALE, c * STREAMS + s, c * STREAMS + s, s);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_SQ4);
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                pack_tile<true>(s, CB_SQ4, s);
            }
            tile_regs_release();
            cb_push_back(CB_SQ4, STREAMS);

            cb_wait_front(CB_SQ4, STREAMS);
            cb_wait_front(CB_U, STREAMS);
            reconfig_data_format<SrcOrder::Regular>(CB_SQ4, CB_U);
            mul_init(CB_SQ4, CB_U);
            tile_regs_acquire();
            for (uint32_t s = 0u; s < STREAMS; ++s) {
                mul_tiles(CB_SQ4, CB_U, s, s, s);
            }
            add_binary_tile_init();
            add_binary_tile(0u, 1u, 0u);
            add_binary_tile(2u, 3u, 2u);
            add_binary_tile(0u, 2u, 0u);
            binop_with_scalar_tile_init();
            mul_unary_tile(0u, INV_M_BITS);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_X);
            pack_tile<true>(0u, CB_X, c);
            tile_regs_release();
            cb_pop_front(CB_SQ4, STREAMS);
            cb_pop_front(CB_U, STREAMS);
        }

        cb_push_back(CB_X, places);
        cb_pop_front(CB_Z, RANK);
        cb_pop_front(CB_NORMED, tiles_of_row);
    }

    inline void run(uint32_t line, uint32_t column) {
        const uint32_t first = (column * PARTS) / WIDE;
        places = ((column + 1u) * PARTS) / WIDE - first;
        tiles_of_row = STREAMS * places;
        mine = column;
        const uint32_t start = (line * TALL) / HIGH;
        const uint32_t rows = ((line + 1u) * TALL) / HIGH - start;

        compute_kernel_hw_startup<SrcOrder::Regular>(CB_NEW, CB_NEW, CB_NEW);
        if constexpr (READS != 0u) {
            cb_wait_front(CB_COL_PACK, STREAMS);
        }

        for (uint32_t t = 0u; t < rows + 2u * READS; ++t) {
            if (t < rows) {
                write_step();
            }
            if constexpr (READS == 0u) {
                continue;
            }
            if (t >= 2u) {
                read_step();
            }
            const bool middle = (t >= 1u && t <= rows);
            if (middle) {
                norm_step();
            }
            if (t < rows && mine == 0u) {
                add_squares();
            }
            if (middle && mine >= 1u && mine <= SUMS) {
                add_parts();
            }
        }

        if constexpr (READS != 0u) {
            cb_pop_front(CB_COL_PACK, STREAMS);
            cb_pop_front(CB_DOWN, tiles_of_row * RANK);
            if constexpr (TAKES != 0u) {
                cb_pop_front(CB_INJECT, tiles_of_row);
            }
            cb_pop_front(CB_UP, tiles_of_row * RANK);
            cb_pop_front(CB_SCALE, tiles_of_row);
        }
    }
};

}

void kernel_main() {
    constexpr uint32_t parts = get_compile_time_arg_val(0);
    constexpr uint32_t rank = get_compile_time_arg_val(1);
    constexpr uint32_t tall = get_compile_time_arg_val(2);
    constexpr uint32_t wide = get_compile_time_arg_val(3);
    constexpr uint32_t high = get_compile_time_arg_val(4);
    constexpr uint32_t update_mode = get_compile_time_arg_val(5);
    constexpr uint32_t ys = get_compile_time_arg_val(6);
    constexpr uint32_t stores = get_compile_time_arg_val(7);
    constexpr uint32_t reads = get_compile_time_arg_val(8);
    constexpr uint32_t takes = get_compile_time_arg_val(9);
    constexpr uint32_t has_sh_gated = get_compile_time_arg_val(10);
    constexpr uint32_t eps_bits = get_compile_time_arg_val(11);
    constexpr uint32_t inv_d_bits = get_compile_time_arg_val(12);
    constexpr uint32_t inv_m_bits = get_compile_time_arg_val(13);

    const uint32_t line = get_arg_val<uint32_t>(0);
    const uint32_t column = get_arg_val<uint32_t>(1);

    GatedCompute<
        parts, rank, tall, wide, high,
        update_mode, ys, stores, reads, takes, has_sh_gated,
        eps_bits, inv_d_bits, inv_m_bits
    > worker{};
    worker.run(line, column);
}
