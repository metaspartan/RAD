#include "rad_tt_muse_engine.hpp"
#include "bh_muse/bh_muse_layout.hpp"
#include "bh_qwen4/bh_qwen4_layout.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef RAD_WITH_TT_METAL
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/discovery/cluster.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/data_formats/bfloat8.hpp>
#include <tt-metalium/data_formats/bfloat4.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>

extern std::shared_ptr<tt::tt_metal::distributed::MeshDevice> rad_tt_shared_get_device(int dev_id);
extern void rad_tt_shared_wake_and_touch(int dev_id);
extern void rad_tt_shared_begin_op(int dev_id);
extern void rad_tt_shared_end_op(int dev_id);
extern void rad_tt_shared_add_dram_bytes(uint64_t bytes);
extern void rad_tt_shared_add_l1_bytes(uint64_t bytes);
extern "C" uint64_t rad_tt_l1_bytes_allocated();
extern "C" uint64_t rad_tt_dram_bytes_allocated();

struct MuseOpGuard {
    int dev_id;
    explicit MuseOpGuard(int d) : dev_id(d) { rad_tt_shared_begin_op(d); }
    ~MuseOpGuard() { rad_tt_shared_end_op(dev_id); }
};

namespace {

using namespace tt::tt_metal;

static constexpr uint32_t M_PREFILL_CHUNK = 2048u;
static constexpr uint32_t M_MAX_TRACE_BUCKETS = 24u;
static constexpr uint32_t M_DS_RING_CAP = 2048u;
static constexpr uint32_t M_DS_RING_TILES = M_DS_RING_CAP / 32u;

static inline uint16_t m_f32_to_bf16(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

static inline float m_bf16_to_f32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float v;
    std::memcpy(&v, &bits, 4);
    return v;
}

static inline uint32_t m_f32_bits(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    return bits;
}

static inline bool m_env_flag(const char* name, bool def_val) {
    const char* e = std::getenv(name);
    if (!e || !e[0]) return def_val;
    if (e[0] == '0') return false;
    if (e[0] == '1') return true;
    return def_val;
}

static inline float m_apply_softcap(float x, float mult, float softcap) {
    float s = x * mult;
    if (softcap > 0.0f) {
        return softcap * std::tanh(s / softcap);
    }
    return s;
}

static std::string m_kpath(const char* rel) {
    const char* root = std::getenv("RAD_TT_KERNEL_DIR");
    if (root && root[0]) return std::string(root) + "/" + rel;
    std::string def = std::string("kernels/tenstorrent/") + rel;
    if (std::filesystem::exists(def)) return def;
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(&m_kpath), &info) && info.dli_fname) {
        std::filesystem::path p(info.dli_fname);
        std::filesystem::path cand = p.parent_path() / rel;
        if (std::filesystem::exists(cand)) return cand.string();
    }
    return def;
}

static std::shared_ptr<distributed::MeshBuffer> m_make_dram(
    const std::shared_ptr<distributed::MeshDevice>& dev,
    uint64_t bytes,
    uint32_t page_size
) {
    uint64_t aligned = ((bytes + page_size - 1u) / page_size) * page_size;
    if (aligned == 0u) aligned = page_size;
    distributed::DeviceLocalBufferConfig cfg{.page_size = page_size, .buffer_type = BufferType::DRAM};
    distributed::ReplicatedBufferConfig rcfg{.size = aligned};
    return distributed::MeshBuffer::create(rcfg, cfg, dev.get());
}

static std::shared_ptr<distributed::MeshBuffer> m_make_l1(
    const std::shared_ptr<distributed::MeshDevice>& dev,
    uint64_t bytes,
    uint32_t page_size
) {
    uint64_t aligned = ((bytes + page_size - 1u) / page_size) * page_size;
    if (aligned == 0u) aligned = page_size;
    distributed::DeviceLocalBufferConfig cfg{.page_size = page_size, .buffer_type = BufferType::L1};
    distributed::ReplicatedBufferConfig rcfg{.size = aligned};
    return distributed::MeshBuffer::create(rcfg, cfg, dev.get());
}

static void m_zero_buf(distributed::MeshCommandQueue& cq, std::shared_ptr<distributed::MeshBuffer> buf) {
    if (!buf) return;
    std::vector<uint32_t> z(static_cast<size_t>((buf->size() + 3u) / 4u), 0u);
    distributed::EnqueueWriteMeshBuffer(cq, buf, z, true);
}

static void m_add_cb(Program& prog, const CoreRangeSet& cores, tt::CBIndex idx, uint32_t n_bytes, uint32_t page_size, tt::DataFormat df) {
    CreateCircularBuffer(
        prog,
        cores,
        CircularBufferConfig(n_bytes, {{idx, df}}).set_page_size(idx, page_size));
}

static void m_add_cb_tile(
    Program& prog,
    const CoreRangeSet& cores,
    tt::CBIndex idx,
    uint32_t n_bytes,
    uint32_t page_size,
    tt::DataFormat df,
    uint32_t tile_h,
    uint32_t tile_w
) {
    CreateCircularBuffer(
        prog,
        cores,
        CircularBufferConfig(n_bytes, {{idx, df}})
            .set_page_size(idx, page_size)
            .set_tile_dims(idx, tt::tt_metal::Tile({tile_h, tile_w})));
}

static void m_compute_bank_layout(
    uint32_t nt,
    uint32_t sub_w,
    uint32_t b_start_n[8],
    uint32_t b_nt[8],
    uint32_t b_blks[8]
) {
    uint32_t n_blocks_total = (nt + sub_w - 1u) / sub_w;
    uint32_t base_blk = n_blocks_total / MUSE_N_BANKS;
    uint32_t rem_blk = n_blocks_total % MUSE_N_BANKS;
    uint32_t cur_n = 0u;
    for (uint32_t b = 0u; b < MUSE_N_BANKS; ++b) {
        uint32_t nb = base_blk + ((b < rem_blk) ? 1u : 0u);
        if (n_blocks_total == 104u) {
            static constexpr uint32_t k104[8] = {14u, 13u, 13u, 13u, 13u, 13u, 13u, 12u};
            nb = k104[b];
        } else if (n_blocks_total == 312u) {
            static constexpr uint32_t k312[8] = {40u, 40u, 40u, 39u, 39u, 39u, 39u, 36u};
            nb = k312[b];
        }
        b_blks[b] = nb;
        b_start_n[b] = cur_n;
        uint32_t span = nb * sub_w;
        uint32_t avail = (nt > cur_n) ? (nt - cur_n) : 0u;
        b_nt[b] = std::min(span, avail);
        cur_n += span;
    }
}

struct MuseRowSeg {
    const float* f32 = nullptr;
    const uint16_t* bf16 = nullptr;
    int rows = 0;
};

static inline uint8_t m_quant_bfp4_nib(uint32_t u, uint32_t shared_exp) {
    uint32_t exp = (u >> 23) & 0xFFu;
    if (exp == 0u || exp == 0xFFu) return 0u;
    uint32_t diff = shared_exp - exp;
    if (diff >= 4u) return 0u;
    uint32_t full_m = 0x800000u | (u & 0x7FFFFFu);
    uint32_t sh = 21u + diff;
    uint32_t m = (full_m >> sh) + ((full_m >> (sh - 1u)) & 1u);
    if (m == 0u) return 0u;
    if (m > 7u) m = 7u;
    return static_cast<uint8_t>(((u >> 28) & 0x08u) | m);
}

static inline uint8_t m_quant_bfp8_byte(uint32_t u, uint32_t shared_exp) {
    uint32_t exp = (u >> 23) & 0xFFu;
    if (exp == 0u || exp == 0xFFu) return 0u;
    uint32_t diff = shared_exp - exp;
    if (diff >= 8u) return 0u;
    uint32_t full_m = 0x800000u | (u & 0x7FFFFFu);
    uint32_t sh = 17u + diff;
    uint32_t m = (full_m >> sh) + ((full_m >> (sh - 1u)) & 1u);
    if (m == 0u) return 0u;
    if (m > 127u) m = 127u;
    return static_cast<uint8_t>(((u >> 24) & 0x80u) | m);
}

static inline void m_pack_face_u_to_tile(
    const uint32_t face_u[16][16],
    uint32_t f,
    bool is_bfp8,
    uint8_t* dst
) {
    uint8_t* exps = dst + f * 16u;
    if (is_bfp8) {
        uint8_t* mats = dst + 64u + f * 256u;
        for (uint32_t r = 0u; r < 16u; ++r) {
            const uint32_t* row = face_u[r];
            uint32_t max_exp = 0u;
            uint32_t max_mant = 0u;
            for (uint32_t c = 0u; c < 16u; ++c) {
                uint32_t u = row[c];
                uint32_t e = (u >> 23) & 0xFFu;
                if (e == 0xFFu) continue;
                if (e > max_exp) {
                    max_exp = e;
                    max_mant = u & 0x7FFFFFu;
                } else if (e == max_exp && (u & 0x7FFFFFu) > max_mant) {
                    max_mant = u & 0x7FFFFFu;
                }
            }
            uint8_t* mdst = mats + r * 16u;
            if (max_exp == 0u) {
                exps[r] = 0u;
                std::memset(mdst, 0, 16u);
                continue;
            }
            uint32_t shared_exp = max_exp;
            if (max_mant >= 0x7F0000u && shared_exp < 254u) {
                ++shared_exp;
            }
            exps[r] = static_cast<uint8_t>(shared_exp);
            for (uint32_t c = 0u; c < 16u; ++c) {
                mdst[c] = m_quant_bfp8_byte(row[c], shared_exp);
            }
        }
    } else {
        uint8_t* mats = dst + 64u + f * 128u;
        for (uint32_t r = 0u; r < 16u; ++r) {
            const uint32_t* row = face_u[r];
            uint32_t max_exp = 0u;
            uint32_t max_mant = 0u;
            for (uint32_t c = 0u; c < 16u; ++c) {
                uint32_t u = row[c];
                uint32_t e = (u >> 23) & 0xFFu;
                if (e == 0xFFu) continue;
                if (e > max_exp) {
                    max_exp = e;
                    max_mant = u & 0x7FFFFFu;
                } else if (e == max_exp && (u & 0x7FFFFFu) > max_mant) {
                    max_mant = u & 0x7FFFFFu;
                }
            }
            uint8_t* mdst = mats + r * 8u;
            if (max_exp == 0u) {
                exps[r] = 0u;
                std::memset(mdst, 0, 8u);
                continue;
            }
            uint32_t shared_exp = max_exp;
            if (max_mant >= 0x700000u && shared_exp < 254u) {
                ++shared_exp;
            }
            exps[r] = static_cast<uint8_t>(shared_exp);
            for (uint32_t p = 0u; p < 8u; ++p) {
                uint8_t n0 = m_quant_bfp4_nib(row[p * 2u], shared_exp);
                uint8_t n1 = m_quant_bfp4_nib(row[p * 2u + 1u], shared_exp);
                mdst[p] = static_cast<uint8_t>(n0 | (n1 << 4));
            }
        }
    }
}

static inline void m_pack_tile_fast_segs(
    const MuseRowSeg* segs,
    int n_segs,
    int n_in,
    int tk,
    int tn,
    bool is_bfp8,
    uint8_t* dst
) {
    uint32_t face_u[16][16];
    for (int f = 0; f < 4; ++f) {
        int fr = (f >> 1) * 16;
        int fc = (f & 1) * 16;
        int in_c0 = tk * 32 + fr;
        int valid_k = std::max(0, std::min(16, n_in - in_c0));
        for (int c = 0; c < 16; ++c) {
            int g_row = tn * 32 + fc + c;
            const float* pf = nullptr;
            const uint16_t* pb = nullptr;
            int rem = g_row;
            for (int si = 0; si < n_segs; ++si) {
                if (rem < segs[si].rows) {
                    size_t off = static_cast<size_t>(rem) * static_cast<size_t>(n_in) + static_cast<size_t>(in_c0);
                    if (segs[si].f32) pf = segs[si].f32 + off;
                    else if (segs[si].bf16) pb = segs[si].bf16 + off;
                    break;
                }
                rem -= segs[si].rows;
            }
            if (pf && valid_k == 16) {
                for (int r = 0; r < 16; ++r) {
                    uint32_t u;
                    std::memcpy(&u, pf + r, 4);
                    face_u[r][c] = u;
                }
            } else if (pb && valid_k == 16) {
                for (int r = 0; r < 16; ++r) {
                    face_u[r][c] = static_cast<uint32_t>(pb[r]) << 16;
                }
            } else if (pf) {
                for (int r = 0; r < valid_k; ++r) {
                    uint32_t u;
                    std::memcpy(&u, pf + r, 4);
                    face_u[r][c] = u;
                }
                for (int r = valid_k; r < 16; ++r) face_u[r][c] = 0u;
            } else if (pb) {
                for (int r = 0; r < valid_k; ++r) {
                    face_u[r][c] = static_cast<uint32_t>(pb[r]) << 16;
                }
                for (int r = valid_k; r < 16; ++r) face_u[r][c] = 0u;
            } else {
                for (int r = 0; r < 16; ++r) face_u[r][c] = 0u;
            }
        }
        m_pack_face_u_to_tile(face_u, static_cast<uint32_t>(f), is_bfp8, dst);
    }
}

static inline void m_pack_face_bfp2_to_tile(
    const uint32_t face_u[16][16],
    uint32_t f,
    uint8_t* dst
) {
    uint8_t* exps = dst + f * 16u;
    uint8_t* mats = dst + 64u + f * 64u;
    for (uint32_t r = 0u; r < 16u; ++r) {
        const uint32_t* row = face_u[r];
        float vals[16];
        float max_abs = 0.0f;
        for (uint32_t c = 0u; c < 16u; ++c) {
            float v;
            std::memcpy(&v, &row[c], 4);
            if (!std::isfinite(v)) v = 0.0f;
            vals[c] = v;
            float a = std::fabs(v);
            if (a > max_abs) max_abs = a;
        }
        uint8_t* mdst = mats + r * 4u;
        if (max_abs == 0.0f) {
            exps[r] = 0u;
            mdst[0] = 0u;
            mdst[1] = 0u;
            mdst[2] = 0u;
            mdst[3] = 0u;
            continue;
        }
        int frexp_e = 0;
        std::frexp(max_abs, &frexp_e);
        int base_e = frexp_e - 1;
        int best_e = base_e;
        float best_err = 1e38f;
        uint8_t best_code[16]{};
        for (int de = 0; de <= 1; ++de) {
            int e = base_e + de;
            if (e < -126) e = -126;
            if (e > 127) e = 127;
            float scale = std::ldexp(1.0f, e);
            float inv_s = std::ldexp(1.0f, -e);
            float err = 0.0f;
            uint8_t code[16];
            for (uint32_t c = 0u; c < 16u; ++c) {
                float a = std::fabs(vals[c]);
                float x = a * inv_s;
                uint32_t m = (x >= 0.5f) ? 1u : 0u;
                float q = m ? scale : 0.0f;
                float d = a - q;
                err += d * d;
                uint32_t sgn = (vals[c] < 0.0f && m != 0u) ? 2u : 0u;
                code[c] = static_cast<uint8_t>(sgn | m);
            }
            if (err < best_err) {
                best_err = err;
                best_e = e;
                std::memcpy(best_code, code, 16u);
            }
        }
        bool live = false;
        for (uint32_t c = 0u; c < 16u; ++c) {
            if (best_code[c] != 0u) {
                live = true;
                break;
            }
        }
        exps[r] = live ? static_cast<uint8_t>(std::clamp(best_e + 127, 0, 254)) : 0u;
        for (uint32_t p = 0u; p < 4u; ++p) {
            mdst[p] = static_cast<uint8_t>(
                (best_code[p * 4u + 0u] << 0) |
                (best_code[p * 4u + 1u] << 2) |
                (best_code[p * 4u + 2u] << 4) |
                (best_code[p * 4u + 3u] << 6));
        }
    }
}

static inline void m_pack_tile_bfp2_segs(
    const MuseRowSeg* segs,
    int n_segs,
    int n_in,
    int tk,
    int tn,
    uint8_t* dst
) {
    uint32_t face_u[16][16];
    for (int f = 0; f < 4; ++f) {
        int fr = (f >> 1) * 16;
        int fc = (f & 1) * 16;
        int in_c0 = tk * 32 + fr;
        int valid_k = std::max(0, std::min(16, n_in - in_c0));
        for (int c = 0; c < 16; ++c) {
            int g_row = tn * 32 + fc + c;
            const float* pf = nullptr;
            const uint16_t* pb = nullptr;
            int rem = g_row;
            for (int si = 0; si < n_segs; ++si) {
                if (rem < segs[si].rows) {
                    size_t off = static_cast<size_t>(rem) * static_cast<size_t>(n_in) + static_cast<size_t>(in_c0);
                    if (segs[si].f32) pf = segs[si].f32 + off;
                    else if (segs[si].bf16) pb = segs[si].bf16 + off;
                    break;
                }
                rem -= segs[si].rows;
            }
            if (pf && valid_k == 16) {
                for (int r = 0; r < 16; ++r) {
                    uint32_t u;
                    std::memcpy(&u, pf + r, 4);
                    face_u[r][c] = u;
                }
            } else if (pb && valid_k == 16) {
                for (int r = 0; r < 16; ++r) {
                    face_u[r][c] = static_cast<uint32_t>(pb[r]) << 16;
                }
            } else if (pf) {
                for (int r = 0; r < valid_k; ++r) {
                    uint32_t u;
                    std::memcpy(&u, pf + r, 4);
                    face_u[r][c] = u;
                }
                for (int r = valid_k; r < 16; ++r) face_u[r][c] = 0u;
            } else if (pb) {
                for (int r = 0; r < valid_k; ++r) {
                    face_u[r][c] = static_cast<uint32_t>(pb[r]) << 16;
                }
                for (int r = valid_k; r < 16; ++r) face_u[r][c] = 0u;
            } else {
                for (int r = 0; r < 16; ++r) face_u[r][c] = 0u;
            }
        }
        m_pack_face_bfp2_to_tile(face_u, static_cast<uint32_t>(f), dst);
    }
}

static std::vector<uint32_t> m_stripe_8banks(
    const std::array<std::vector<uint8_t>, 8>& banks,
    uint64_t& out_bytes
) {
    uint64_t max_b = 0u;
    for (uint32_t b = 0u; b < MUSE_N_BANKS; ++b) {
        if (banks[b].size() > max_b) max_b = static_cast<uint64_t>(banks[b].size());
    }
    uint64_t n_chunks = (max_b + MUSE_BANK_PAGE - 1u) / MUSE_BANK_PAGE;
    if (n_chunks == 0u) n_chunks = 1u;
    out_bytes = n_chunks * MUSE_N_BANKS * MUSE_BANK_PAGE;
    std::vector<uint32_t> words(static_cast<size_t>(out_bytes / 4u), 0u);
    uint8_t* raw = reinterpret_cast<uint8_t*>(words.data());
    uint32_t n_thr = (n_chunks >= 64u) ? 8u : 1u;
    if (n_thr == 1u) {
        for (uint64_t c = 0u; c < n_chunks; ++c) {
            uint64_t src_off = c * MUSE_BANK_PAGE;
            for (uint32_t b = 0u; b < MUSE_N_BANKS; ++b) {
                if (src_off >= banks[b].size()) continue;
                size_t copy_n = std::min<size_t>(MUSE_BANK_PAGE, banks[b].size() - static_cast<size_t>(src_off));
                uint64_t dst_off = (c * MUSE_N_BANKS + b) * MUSE_BANK_PAGE;
                std::memcpy(raw + dst_off, banks[b].data() + src_off, copy_n);
            }
        }
    } else {
        std::array<std::thread, 8> thr;
        for (uint32_t t = 0u; t < 8u; ++t) {
            thr[t] = std::thread([&, t]() {
                uint64_t c0 = (n_chunks * t) / 8u;
                uint64_t c1 = (n_chunks * (t + 1u)) / 8u;
                for (uint64_t c = c0; c < c1; ++c) {
                    uint64_t src_off = c * MUSE_BANK_PAGE;
                    for (uint32_t b = 0u; b < MUSE_N_BANKS; ++b) {
                        if (src_off >= banks[b].size()) continue;
                        size_t copy_n = std::min<size_t>(MUSE_BANK_PAGE, banks[b].size() - static_cast<size_t>(src_off));
                        uint64_t dst_off = (c * MUSE_N_BANKS + b) * MUSE_BANK_PAGE;
                        std::memcpy(raw + dst_off, banks[b].data() + src_off, copy_n);
                    }
                }
            });
        }
        for (uint32_t t = 0u; t < 8u; ++t) thr[t].join();
    }
    return words;
}

static std::vector<uint16_t> m_tilize_1d_bcast(const float* data, int n_elems, uint32_t nt) {
    std::vector<uint16_t> out(static_cast<size_t>(nt) * 1024u, 0u);
    for (uint32_t t = 0u; t < nt; ++t) {
        uint16_t* tile = out.data() + static_cast<size_t>(t) * 1024u;
        for (uint32_t c = 0u; c < 32u; ++c) {
            int idx = static_cast<int>(t * 32u + c);
            uint16_t v = (idx < n_elems) ? m_f32_to_bf16(data[idx]) : 0u;
            for (uint32_t r = 0u; r < 32u; ++r) {
                tile[muse_tile_elem_off(r, c)] = v;
            }
        }
    }
    return out;
}

static std::vector<uint16_t> m_build_rope_table_128(float rope_theta) {
    constexpr int half = 64;
    std::array<double, half> inv_freq{};
    for (int i = 0; i < half; ++i) {
        inv_freq[i] = std::pow(static_cast<double>(rope_theta), -2.0 * static_cast<double>(i) / 128.0);
    }
    std::vector<uint16_t> out(256u * 1024u, 0u);
    for (uint32_t pt = 0u; pt < 32u; ++pt) {
        uint16_t* c0_lo = out.data() + (static_cast<size_t>(pt) * 4u + 0u) * 1024u;
        uint16_t* s0_lo = out.data() + (static_cast<size_t>(pt) * 4u + 1u) * 1024u;
        uint16_t* c1_lo = out.data() + (static_cast<size_t>(pt) * 4u + 2u) * 1024u;
        uint16_t* s1_lo = out.data() + (static_cast<size_t>(pt) * 4u + 3u) * 1024u;
        uint16_t* c0_hi = out.data() + (128u + static_cast<size_t>(pt) * 4u + 0u) * 1024u;
        uint16_t* s0_hi = out.data() + (128u + static_cast<size_t>(pt) * 4u + 1u) * 1024u;
        uint16_t* c1_hi = out.data() + (128u + static_cast<size_t>(pt) * 4u + 2u) * 1024u;
        uint16_t* s1_hi = out.data() + (128u + static_cast<size_t>(pt) * 4u + 3u) * 1024u;
        for (uint32_t r = 0u; r < 32u; ++r) {
            double pos_lo = static_cast<double>(pt * 32u + r);
            double pos_hi = pos_lo * 1024.0;
            for (int c = 0; c < 32; ++c) {
                uint32_t off = muse_tile_elem_off(r, static_cast<uint32_t>(c));
                double a0_lo = pos_lo * inv_freq[c];
                double a0_hi = pos_hi * inv_freq[c];
                double a1_lo = pos_lo * inv_freq[32 + c];
                double a1_hi = pos_hi * inv_freq[32 + c];
                c0_lo[off] = m_f32_to_bf16(static_cast<float>(std::cos(a0_lo)));
                s0_lo[off] = m_f32_to_bf16(static_cast<float>(std::sin(a0_lo)));
                c0_hi[off] = m_f32_to_bf16(static_cast<float>(std::cos(a0_hi)));
                s0_hi[off] = m_f32_to_bf16(static_cast<float>(std::sin(a0_hi)));
                c1_lo[off] = m_f32_to_bf16(static_cast<float>(std::cos(a1_lo)));
                s1_lo[off] = m_f32_to_bf16(static_cast<float>(std::sin(a1_lo)));
                c1_hi[off] = m_f32_to_bf16(static_cast<float>(std::cos(a1_hi)));
                s1_hi[off] = m_f32_to_bf16(static_cast<float>(std::sin(a1_hi)));
            }
        }
    }
    return out;
}

static std::vector<uint16_t> m_build_fwht_h32() {
    std::vector<uint16_t> out(2u * 1024u, 0u);
    uint16_t* h_tile = out.data();
    uint16_t* ht_tile = out.data() + 1024u;
    double signs[32];
    for (uint32_t i = 0u; i < 32u; ++i) {
        uint32_t x = (i + 1u) * 0x9E3779B9u;
        x ^= x >> 16;
        x *= 0x85EBCA6Bu;
        x ^= x >> 13;
        x *= 0xC2B2AE35u;
        x ^= x >> 16;
        signs[i] = (x & 1u) ? -1.0 : 1.0;
    }
    const double inv_s = 1.0 / std::sqrt(32.0);
    for (uint32_t r = 0u; r < 32u; ++r) {
        for (uint32_t c = 0u; c < 32u; ++c) {
            uint32_t v = r & c;
            uint32_t p = 0u;
            while (v != 0u) {
                p ^= (v & 1u);
                v >>= 1;
            }
            double val = signs[r] * (p ? -inv_s : inv_s);
            uint16_t bf = m_f32_to_bf16(static_cast<float>(val));
            h_tile[muse_tile_elem_off(r, c)] = bf;
            ht_tile[muse_tile_elem_off(c, r)] = bf;
        }
    }
    return out;
}

struct MuseDenseWeight {
    int n_out = 0;
    int n_in = 0;
    uint32_t kt = 0u;
    uint32_t nt = 0u;
    uint32_t sub_w = 4u;
    uint32_t tile_bytes = MUSE_TILE_BFP4;
    bool is_bfp8 = false;
    bool is_l1 = false;
    bool loaded = false;
    uint32_t b_start_n[8]{};
    uint32_t b_nt[8]{};
    uint32_t b_blks[8]{};
    uint64_t total_bytes = 0u;
    std::shared_ptr<distributed::MeshBuffer> buf;
};

struct MuseVecWeight {
    int n_elems = 0;
    uint32_t nt = 0u;
    bool loaded = false;
    std::shared_ptr<distributed::MeshBuffer> buf;
    std::vector<float> host_f32;
};

struct MuseLayerWeights {
    MuseDenseWeight qkvg;
    MuseDenseWeight o;
    MuseDenseWeight ffn_gu;
    MuseDenseWeight ffn_down;
    MuseVecWeight attn_norm;
    MuseVecWeight post_attn_norm;
    MuseVecWeight ffn_norm;
    MuseVecWeight post_ffn_norm;
    MuseVecWeight q_norm;
    MuseVecWeight k_norm;
    bool is_swa = true;
    bool no_rope = false;
    bool interleaved_rope = false;
    int glob_idx = -1;
    int swa_idx = -1;
    std::vector<uint16_t> stage_q_bf16;
    std::vector<uint16_t> stage_gate_bf16;
    std::vector<uint16_t> stage_k_bf16;
    int stage_q_out = 0;
    int stage_gate_out = 0;
    int stage_k_out = 0;
    int stage_in = 0;
    std::vector<uint16_t> stage_ffn_gate_bf16;
    int stage_ffn_out = 0;
    int stage_ffn_in = 0;
};

struct MuseDsLayerWeights {
    MuseDenseWeight qkv;
    MuseDenseWeight kv;
    MuseDenseWeight o;
    MuseDenseWeight ffn_gu;
    MuseDenseWeight gate;
    MuseDenseWeight up;
    MuseDenseWeight down;
    MuseDenseWeight conv_proj;
    MuseDenseWeight ffn_conv_proj;
    MuseVecWeight in_norm;
    MuseVecWeight post_norm;
    MuseVecWeight q_norm;
    MuseVecWeight k_norm;
    MuseVecWeight base_kern;
    MuseVecWeight ffn_base_kern;
    std::vector<uint16_t> stage_q_bf16;
    std::vector<uint16_t> stage_k_bf16;
    std::vector<uint16_t> stage_gate_bf16;
    int stage_q_out = 0;
    int stage_k_out = 0;
    int stage_in = 0;
    int stage_gate_out = 0;
    int stage_gate_in = 0;
};

struct MuseSeqState {
    bool initialized = false;
    uint32_t allocated_kv_slabs = 0u;
    int ds_kv_synced_pos = 0;
    std::vector<std::shared_ptr<distributed::MeshBuffer>> swa_k_rings;
    std::vector<std::shared_ptr<distributed::MeshBuffer>> swa_v_rings;
    std::vector<std::vector<std::shared_ptr<distributed::MeshBuffer>>> glob_k_slabs;
    std::vector<std::vector<std::shared_ptr<distributed::MeshBuffer>>> glob_v_slabs;
    std::shared_ptr<distributed::MeshBuffer> kv_page_table_buf;
    std::vector<uint32_t> kv_page_table_host;
    std::shared_ptr<distributed::MeshBuffer> ds_tap_ring;
    std::vector<std::shared_ptr<distributed::MeshBuffer>> ds_k_ring;
    std::vector<std::shared_ptr<distributed::MeshBuffer>> ds_v_ring;
};

struct MusePipelinePack {
    std::vector<distributed::MeshWorkload> workloads;
    distributed::MeshTraceId trace_id{};
    bool binaries_warmed = false;
    bool has_trace = false;
    bool trace_failed = false;
    uint64_t last_use = 0u;
};

struct MuseEngine {
    int dev_id = 0;
    int n_layers = 52;
    int n_embd = 6656;
    int n_ff = 19968;
    int n_head = 32;
    int n_head_kv = 2;
    int head_dim = 128;
    int vocab_size = 202048;
    int max_ctx = 32768;
    int swa_window = 2048;
    float rope_theta = 500000.0f;
    float rms_eps = 1e-5f;
    float post_norm_eps = 1e-8f;
    float qk_scale_factor = 3.87f;
    float output_multiplier = 0.19611613513818404f;
    float final_logit_softcap = 20.0f;
    int kv_tq_bits = 0;
    bool finalized = false;

    bool has_dstreamer = false;
    int ds_n_layers = 0;
    int ds_n_head = 32;
    int ds_n_head_kv = 2;
    std::vector<int> tap_layers;
    std::unordered_map<int, int> layer_to_tap;
    int ds_k = 8;
    int ds_group_size = 32;
    int ds_mask_id = 200008;
    int ds_rank = 64;
    int ds_vocab = 0;
    float ds_softcap = 0.0f;
    uint32_t ds_causal_block = 0u;
    std::vector<uint16_t> ds_pred_cb;
    std::vector<uint16_t> ds_succ_cb;

    std::shared_ptr<distributed::MeshDevice> dev;
    distributed::MeshCoordinateRange dev_range{distributed::MeshCoordinate(0, 0)};
    CoreCoord grid_size{1, 1};
    std::array<CoreCoord, 8> bank_core0{};
    std::array<CoreCoord, 8> bank_core1{};
    std::shared_ptr<distributed::MeshBuffer> sync_l1_buf;

    std::vector<uint16_t> tok_embd_host;
    std::vector<float> tok_embd_rms;
    int tok_embd_vocab = 0;
    uint32_t tok_embd_half_vocab = 0u;
    std::shared_ptr<distributed::MeshBuffer> tok_embd_lo_buf;
    std::shared_ptr<distributed::MeshBuffer> tok_embd_hi_buf;
    std::shared_ptr<distributed::MeshBuffer> embd_in_1t_buf;
    std::array<std::vector<uint32_t>, 4> embd_stage_1t_ring;
    std::array<std::vector<uint32_t>, 4> embd_stage_pf_ring;
    uint32_t embd_stage_1t_idx = 0u;
    uint32_t embd_stage_pf_idx = 0u;
    std::shared_ptr<distributed::MeshBuffer> cos_sin_rope_buf;
    std::shared_ptr<distributed::MeshBuffer> fwht_h32_buf;
    MuseDenseWeight lm_head;
    MuseDenseWeight lm_head_lo;
    bool lm_head_2stage = false;
    uint32_t lm_kt_hi = 0u;
    std::vector<uint8_t> lm_tile_perm;
    std::vector<uint16_t> lm_host_bf16;
    int lm_host_out = 0;
    int lm_host_in = 0;
    std::vector<uint32_t> lm_y_read_words;
    MuseDenseWeight ds_lm_head;
    std::vector<int32_t> ds_lm_id_map;
    MuseVecWeight out_norm;
    std::vector<MuseLayerWeights> layers;
    uint32_t n_swa_layers = 0u;
    uint32_t n_glob_layers = 0u;

    MuseDenseWeight ds_fc;
    std::vector<MuseDenseWeight> ds_fc_parts;
    MuseDenseWeight ds_sel_proj;
    MuseVecWeight ds_hid_norm;
    MuseVecWeight ds_out_norm;
    std::vector<MuseDsLayerWeights> ds_layers;

    std::shared_ptr<distributed::MeshBuffer> ctrl_buf;
    std::shared_ptr<distributed::MeshBuffer> x_buf;
    std::shared_ptr<distributed::MeshBuffer> y_buf;
    std::shared_ptr<distributed::MeshBuffer> y_pf_buf;
    std::shared_ptr<distributed::MeshBuffer> delta_buf;
    std::shared_ptr<distributed::MeshBuffer> q_buf;
    std::shared_ptr<distributed::MeshBuffer> gate_buf;
    std::shared_ptr<distributed::MeshBuffer> k_buf;
    std::shared_ptr<distributed::MeshBuffer> v_buf;
    std::shared_ptr<distributed::MeshBuffer> attn_out_buf;
    std::shared_ptr<distributed::MeshBuffer> attn_out_pf_buf;
    std::shared_ptr<distributed::MeshBuffer> ffn_act_buf;
    std::shared_ptr<distributed::MeshBuffer> ffn_act_pf_buf;
    std::shared_ptr<distributed::MeshBuffer> tap_buf;
    std::vector<std::shared_ptr<distributed::MeshBuffer>> tap_bufs;
    std::shared_ptr<distributed::MeshBuffer> tree_k_buf;
    std::shared_ptr<distributed::MeshBuffer> tree_v_buf;
    std::shared_ptr<distributed::MeshBuffer> lm_in_1t_buf;
    std::shared_ptr<distributed::MeshBuffer> lm_out_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_x_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_x_next_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_conv_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_dyn_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_y_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_delta_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_act_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_q_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_k_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_k_rot_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_v_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_attn_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_ctx_a_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_ctx_b_buf;
    std::shared_ptr<distributed::MeshBuffer> ds_h_proj_buf;
    std::shared_ptr<distributed::MeshBuffer> multi_kvpt_buf;
    std::vector<uint32_t> multi_kvpt_host;
    std::shared_ptr<distributed::MeshBuffer> multi_swapt_buf;
    std::vector<uint32_t> multi_swapt_host;
    std::shared_ptr<distributed::MeshBuffer> multi_ds_pt_buf;
    std::vector<uint32_t> multi_ds_pt_host;
    int last_spec_n_seqs = 0;
    std::array<int32_t, 8> last_spec_seq_ids{};
    std::array<int32_t, 8> last_spec_pos0s{};
    std::array<int32_t, 8> last_spec_n_toks{};
    std::array<int32_t, 32> last_spec_row_pos{};
    int last_spec_total_rows = 0;
    std::array<std::vector<uint32_t>, 4> ctrl_stage_ring;
    uint32_t ctrl_stage_idx = 0u;
    std::vector<uint32_t> lm_out_words;
    bool debug_l0_done = false;
    bool debug_pf_done = false;
    bool prof_dec_done = false;
    bool prof_pf_done = false;
    std::vector<float> dbg_l0_q;
    std::vector<float> dbg_l0_qn;
    std::vector<float> dbg_l0_kn;
    std::vector<float> dbg_l3_qn;
    std::vector<float> dbg_l3_kn;
    std::vector<float> dbg_l0_o;
    std::vector<float> dbg_l0_gate;
    std::vector<float> dbg_l0_up;
    std::vector<float> dbg_l0_down;
    std::vector<uint16_t> dbg_lm_head_bf16;
    int dbg_lm_out = 0;
    int dbg_lm_in = 0;

    std::array<MuseSeqState, MUSE_MAX_SEQS> seqs;
    std::unordered_map<uint64_t, MusePipelinePack> decode_cache;
    std::unordered_map<uint64_t, MusePipelinePack> prefill_cache;
    std::unordered_map<uint64_t, MusePipelinePack> commit_cache;
    std::unordered_map<uint64_t, MusePipelinePack> ds_draft_cache;
    std::unordered_map<uint64_t, MusePipelinePack> ds_sync_cache;
    std::unordered_map<uint64_t, MusePipelinePack> ds_draft_multi_cache;
    std::unordered_map<uint64_t, MusePipelinePack> ds_sync_multi_cache;
    uint64_t trace_clock = 0u;
    std::mutex exec_mtx;

    uint32_t embd_tiles() const { return static_cast<uint32_t>((n_embd + 31) / 32); }
    uint32_t ff_tiles() const { return static_cast<uint32_t>((n_ff + 31) / 32); }
    uint32_t kv_mode_u32() const { return (kv_tq_bits == 4) ? 4u : 0u; }

    void init_cores_and_sync() {
        grid_size = dev->compute_with_storage_grid_size();
        auto dram_cores0 = dev->get_optimal_dram_bank_to_logical_worker_assignment(NOC::NOC_0, distributed::MeshCoordinate(0, 0));
        auto dram_cores1 = dev->get_optimal_dram_bank_to_logical_worker_assignment(NOC::NOC_1, distributed::MeshCoordinate(0, 0));
        std::set<CoreCoord> used;
        for (uint32_t b = 0u; b < MUSE_N_BANKS; ++b) {
            CoreCoord c = (b < dram_cores0.size()) ? dram_cores0[b] : CoreCoord{b % grid_size.x, b / grid_size.x};
            bank_core0[b] = c;
            used.insert(c);
        }
        auto pick_nearest = [&](CoreCoord ref) -> CoreCoord {
            CoreCoord best{0, 0};
            int best_d = 1 << 30;
            bool found = false;
            for (uint32_t y = 0u; y < grid_size.y; ++y) {
                for (uint32_t x = 0u; x < grid_size.x; ++x) {
                    CoreCoord c{x, y};
                    if (used.count(c)) continue;
                    int d = std::abs(static_cast<int>(x) - static_cast<int>(ref.x)) +
                            std::abs(static_cast<int>(y) - static_cast<int>(ref.y));
                    if (d < best_d) {
                        best_d = d;
                        best = c;
                        found = true;
                    }
                }
            }
            if (!found) return ref;
            used.insert(best);
            return best;
        };
        for (uint32_t b = 0u; b < MUSE_N_BANKS; ++b) {
            CoreCoord cand = (b < dram_cores1.size()) ? dram_cores1[b] : bank_core0[b];
            if (!used.count(cand)) {
                used.insert(cand);
                bank_core1[b] = cand;
            } else {
                bank_core1[b] = pick_nearest(cand);
            }
        }
        uint32_t total_cores = grid_size.x * grid_size.y;
        CoreRangeSet sync_crs(CoreRange({0u, 0u}, {grid_size.x - 1u, grid_size.y - 1u}));
        ShardSpecBuffer shard_spec(sync_crs, {1u, 1u}, ShardOrientation::ROW_MAJOR, {1u, 1u}, {total_cores, 1u});
        distributed::DeviceLocalBufferConfig sync_cfg{
            .page_size = 1024u,
            .buffer_type = BufferType::L1,
            .sharding_args = BufferShardingArgs(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED),
        };
        sync_l1_buf = distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = total_cores * 1024u}, sync_cfg, dev.get());
        auto& cq = dev->mesh_command_queue(0);
        m_zero_buf(cq, sync_l1_buf);
        rad_tt_shared_add_l1_bytes(total_cores * 1024u);
    }

    void release_trace_pack(MusePipelinePack& p) {
        if (p.has_trace && dev) {
            try {
                dev->release_mesh_trace(p.trace_id);
            } catch (const std::exception&) {
            }
            p.has_trace = false;
        }
        p.trace_failed = false;
    }

    bool has_any_trace() const {
        for (const auto& kv : decode_cache) if (kv.second.has_trace) return true;
        for (const auto& kv : prefill_cache) if (kv.second.has_trace) return true;
        for (const auto& kv : commit_cache) if (kv.second.has_trace) return true;
        for (const auto& kv : ds_draft_cache) if (kv.second.has_trace) return true;
        for (const auto& kv : ds_sync_cache) if (kv.second.has_trace) return true;
        for (const auto& kv : ds_draft_multi_cache) if (kv.second.has_trace) return true;
        for (const auto& kv : ds_sync_multi_cache) if (kv.second.has_trace) return true;
        return false;
    }

    void release_traces_for_alloc() {
        if (!dev) return;
        if (has_any_trace()) {
            distributed::Finish(dev->mesh_command_queue(0));
            release_all_traces();
        }
    }

    void release_all_traces() {
        for (auto& kv : decode_cache) release_trace_pack(kv.second);
        for (auto& kv : prefill_cache) release_trace_pack(kv.second);
        for (auto& kv : commit_cache) release_trace_pack(kv.second);
        for (auto& kv : ds_draft_cache) release_trace_pack(kv.second);
        for (auto& kv : ds_sync_cache) release_trace_pack(kv.second);
        for (auto& kv : ds_draft_multi_cache) release_trace_pack(kv.second);
        for (auto& kv : ds_sync_multi_cache) release_trace_pack(kv.second);
    }

    size_t count_active_traces() const {
        size_t active = 0u;
        for (const auto& kv : decode_cache) if (kv.second.has_trace) ++active;
        for (const auto& kv : prefill_cache) if (kv.second.has_trace) ++active;
        for (const auto& kv : commit_cache) if (kv.second.has_trace) ++active;
        for (const auto& kv : ds_draft_cache) if (kv.second.has_trace) ++active;
        for (const auto& kv : ds_sync_cache) if (kv.second.has_trace) ++active;
        for (const auto& kv : ds_draft_multi_cache) if (kv.second.has_trace) ++active;
        for (const auto& kv : ds_sync_multi_cache) if (kv.second.has_trace) ++active;
        return active;
    }

    void evict_global_traces_if_full() {
        while (count_active_traces() >= M_MAX_TRACE_BUCKETS) {
            MusePipelinePack* oldest = nullptr;
            auto scan = [&](std::unordered_map<uint64_t, MusePipelinePack>& cache) {
                for (auto& kv : cache) {
                    if (!kv.second.has_trace) continue;
                    if (!oldest || kv.second.last_use < oldest->last_use) {
                        oldest = &kv.second;
                    }
                }
            };
            scan(decode_cache);
            scan(prefill_cache);
            scan(commit_cache);
            scan(ds_draft_cache);
            scan(ds_sync_cache);
            scan(ds_draft_multi_cache);
            scan(ds_sync_multi_cache);
            if (!oldest) break;
            if (dev) distributed::Finish(dev->mesh_command_queue(0));
            release_trace_pack(*oldest);
        }
    }

    void ensure_global_kv_slabs(int seq_id, uint32_t need_tokens) {
        if (seq_id < 0 || seq_id >= static_cast<int>(MUSE_MAX_SEQS) || n_glob_layers == 0u) return;
        auto& sq = seqs[seq_id];
        if (!sq.initialized) return;
        uint32_t capped = (max_ctx > 0) ? std::min<uint32_t>(need_tokens, static_cast<uint32_t>(max_ctx)) : need_tokens;
        uint32_t need_slabs = std::max<uint32_t>(1u, (capped + MUSE_KV_SLAB_TOKENS - 1u) / MUSE_KV_SLAB_TOKENS);
        if (need_slabs > MUSE_MAX_KV_SLABS) need_slabs = MUSE_MAX_KV_SLABS;
        if (sq.allocated_kv_slabs >= need_slabs) return;

        auto& cq = dev->mesh_command_queue(0);
        distributed::Finish(cq);
        release_all_traces();

        uint32_t kvm = kv_mode_u32();
        uint32_t page_sz = (kvm == 4u) ? MUSE_TILE_BFP4 : MUSE_TILE_BF16;
        uint64_t slab_bytes = static_cast<uint64_t>(MUSE_N_BANKS) * MUSE_KV_SLAB_BLKS * page_sz;
        uint64_t added = 0u;
        for (uint32_t s = sq.allocated_kv_slabs; s < need_slabs; ++s) {
            for (uint32_t g = 0u; g < n_glob_layers; ++g) {
                auto kb = m_make_dram(dev, slab_bytes, page_sz);
                auto vb = m_make_dram(dev, slab_bytes, page_sz);
                added += kb->size() + vb->size();
                sq.glob_k_slabs[g][s] = kb;
                sq.glob_v_slabs[g][s] = vb;
                size_t pt_base = static_cast<size_t>(g) * (MUSE_KV_PAGE_TABLE_BYTES / 4u);
                sq.kv_page_table_host[pt_base + static_cast<size_t>(s) * 2u + 0u] = static_cast<uint32_t>(kb->address());
                sq.kv_page_table_host[pt_base + static_cast<size_t>(s) * 2u + 1u] = static_cast<uint32_t>(vb->address());
            }
        }
        sq.allocated_kv_slabs = need_slabs;
        rad_tt_shared_add_dram_bytes(added);
        distributed::EnqueueWriteMeshBuffer(cq, sq.kv_page_table_buf, sq.kv_page_table_host, true);
        if (multi_kvpt_buf && !multi_kvpt_host.empty()) {
            size_t words_per_seq = static_cast<size_t>(n_glob_layers) * (MUSE_KV_PAGE_TABLE_BYTES / 4u);
            size_t dst_off = static_cast<size_t>(seq_id) * words_per_seq;
            if (dst_off + sq.kv_page_table_host.size() <= multi_kvpt_host.size()) {
                std::memcpy(multi_kvpt_host.data() + dst_off, sq.kv_page_table_host.data(), sq.kv_page_table_host.size() * sizeof(uint32_t));
                distributed::EnqueueWriteMeshBuffer(cq, multi_kvpt_buf, multi_kvpt_host, true);
            }
        }
    }

    void ensure_seq_ds_rings(int seq_id) {
        if (seq_id < 0 || seq_id >= static_cast<int>(MUSE_MAX_SEQS)) return;
        if (!has_dstreamer || ds_n_layers <= 0) return;
        auto& sq = seqs[seq_id];
        if (!sq.ds_k_ring.empty() && static_cast<int>(sq.ds_k_ring.size()) == ds_n_layers) {
            if (multi_ds_pt_buf && !multi_ds_pt_host.empty()) {
                bool dirty = false;
                for (int dl = 0; dl < ds_n_layers; ++dl) {
                    size_t pbase = static_cast<size_t>(dl) * (MUSE_KV_PAGE_TABLE_BYTES / 4u);
                    uint32_t ka = static_cast<uint32_t>(sq.ds_k_ring[dl]->address());
                    uint32_t va = static_cast<uint32_t>(sq.ds_v_ring[dl]->address());
                    if (multi_ds_pt_host[pbase + static_cast<size_t>(seq_id)] != ka ||
                        multi_ds_pt_host[pbase + 16u + static_cast<size_t>(seq_id)] != va) {
                        multi_ds_pt_host[pbase + static_cast<size_t>(seq_id)] = ka;
                        multi_ds_pt_host[pbase + 16u + static_cast<size_t>(seq_id)] = va;
                        dirty = true;
                    }
                }
                if (dirty) {
                    distributed::EnqueueWriteMeshBuffer(dev->mesh_command_queue(0), multi_ds_pt_buf, multi_ds_pt_host, true);
                }
            }
            return;
        }
        distributed::Finish(dev->mesh_command_queue(0));
        release_all_traces();
        uint64_t added = 0u;
        sq.ds_k_ring.resize(ds_n_layers);
        sq.ds_v_ring.resize(ds_n_layers);
        uint32_t d_kv_tiles = static_cast<uint32_t>(ds_n_head_kv > 0 ? ds_n_head_kv : n_head_kv) * 4u;
        for (int dl = 0; dl < ds_n_layers; ++dl) {
            sq.ds_k_ring[dl] = m_make_dram(dev, static_cast<uint64_t>(M_DS_RING_TILES) * d_kv_tiles * MUSE_TILE_BF16, MUSE_TILE_BF16);
            sq.ds_v_ring[dl] = m_make_dram(dev, static_cast<uint64_t>(M_DS_RING_TILES) * d_kv_tiles * MUSE_TILE_BF16, MUSE_TILE_BF16);
            added += sq.ds_k_ring[dl]->size() + sq.ds_v_ring[dl]->size();
            if (!multi_ds_pt_host.empty()) {
                size_t pbase = static_cast<size_t>(dl) * (MUSE_KV_PAGE_TABLE_BYTES / 4u);
                multi_ds_pt_host[pbase + static_cast<size_t>(seq_id)] = static_cast<uint32_t>(sq.ds_k_ring[dl]->address());
                multi_ds_pt_host[pbase + 16u + static_cast<size_t>(seq_id)] = static_cast<uint32_t>(sq.ds_v_ring[dl]->address());
            }
        }
        if (multi_ds_pt_buf && !multi_ds_pt_host.empty()) {
            distributed::EnqueueWriteMeshBuffer(dev->mesh_command_queue(0), multi_ds_pt_buf, multi_ds_pt_host, true);
        }
        sq.ds_kv_synced_pos = 0;
        rad_tt_shared_add_dram_bytes(added);
    }

    void init_seq_state(int seq_id) {
        if (seq_id < 0 || seq_id >= static_cast<int>(MUSE_MAX_SEQS)) return;
        auto& sq = seqs[seq_id];
        if (sq.initialized) {
            ensure_seq_ds_rings(seq_id);
            return;
        }
        distributed::Finish(dev->mesh_command_queue(0));
        release_all_traces();

        uint32_t swa_page_sz = MUSE_TILE_BF16;
        uint64_t ring_bytes = static_cast<uint64_t>(MUSE_N_BANKS) * MUSE_SWA_BLKS * swa_page_sz;
        uint64_t added = 0u;
        sq.swa_k_rings.resize(n_swa_layers);
        sq.swa_v_rings.resize(n_swa_layers);
        for (uint32_t s = 0u; s < n_swa_layers; ++s) {
            sq.swa_k_rings[s] = m_make_dram(dev, ring_bytes, swa_page_sz);
            sq.swa_v_rings[s] = m_make_dram(dev, ring_bytes, swa_page_sz);
            added += sq.swa_k_rings[s]->size() + sq.swa_v_rings[s]->size();
            if (!multi_swapt_host.empty()) {
                size_t pbase = static_cast<size_t>(s) * (MUSE_KV_PAGE_TABLE_BYTES / 4u);
                multi_swapt_host[pbase + static_cast<size_t>(seq_id)] = static_cast<uint32_t>(sq.swa_k_rings[s]->address());
                multi_swapt_host[pbase + 16u + static_cast<size_t>(seq_id)] = static_cast<uint32_t>(sq.swa_v_rings[s]->address());
            }
        }
        if (multi_swapt_buf && !multi_swapt_host.empty()) {
            distributed::EnqueueWriteMeshBuffer(dev->mesh_command_queue(0), multi_swapt_buf, multi_swapt_host, true);
        }
        sq.glob_k_slabs.assign(n_glob_layers, std::vector<std::shared_ptr<distributed::MeshBuffer>>(MUSE_MAX_KV_SLABS));
        sq.glob_v_slabs.assign(n_glob_layers, std::vector<std::shared_ptr<distributed::MeshBuffer>>(MUSE_MAX_KV_SLABS));
        sq.allocated_kv_slabs = 0u;
        if (n_glob_layers > 0u) {
            uint64_t pt_bytes = static_cast<uint64_t>(n_glob_layers) * MUSE_KV_PAGE_TABLE_BYTES;
            sq.kv_page_table_buf = m_make_dram(dev, pt_bytes, MUSE_KV_PAGE_TABLE_BYTES);
            sq.kv_page_table_host.assign(static_cast<size_t>(pt_bytes / 4u), 0u);
            added += sq.kv_page_table_buf->size();
        }
        sq.ds_kv_synced_pos = 0;
        sq.initialized = true;
        rad_tt_shared_add_dram_bytes(added);
        ensure_seq_ds_rings(seq_id);
        ensure_global_kv_slabs(seq_id, 2u * MUSE_KV_SLAB_TOKENS);
    }

    int upload_banked_dense_segs(
        MuseDenseWeight& dst,
        const MuseRowSeg* segs,
        int n_segs,
        int n_in,
        bool is_bfp8,
        uint32_t sub_w,
        bool interleave_gu = false,
        const MuseRowSeg* up_seg = nullptr
    ) {
        int base_out = 0;
        for (int i = 0; i < n_segs; ++i) base_out += segs[i].rows;
        int eff_out = interleave_gu ? (base_out * 2) : base_out;
        uint32_t kt = static_cast<uint32_t>((n_in + 31) / 32);
        uint32_t nt = static_cast<uint32_t>((eff_out + 31) / 32);
        uint32_t tbytes = is_bfp8 ? MUSE_TILE_BFP8 : MUSE_TILE_BFP4;
        uint32_t b_start_n[8], b_nt[8], b_blks[8];
        m_compute_bank_layout(nt, sub_w, b_start_n, b_nt, b_blks);

        struct PackJob {
            uint32_t bank;
            uint32_t g_n0;
            uint32_t cur_w;
            size_t bank_off;
        };
        std::array<std::vector<uint8_t>, 8> banks;
        std::vector<PackJob> jobs;
        for (uint32_t b = 0u; b < MUSE_N_BANKS; ++b) {
            size_t b_bytes = 0u;
            for (uint32_t bi = 0u; bi < b_blks[b]; ++bi) {
                uint32_t local_n = bi * sub_w;
                uint32_t cur_w = std::min(sub_w, b_nt[b] - local_n);
                jobs.push_back(PackJob{b, b_start_n[b] + local_n, cur_w, b_bytes});
                b_bytes += static_cast<size_t>(kt) * cur_w * tbytes;
            }
            banks[b].resize(b_bytes);
        }

        uint32_t hw = std::thread::hardware_concurrency();
        size_t n_thr = std::min<size_t>(
            jobs.size(),
            static_cast<size_t>(std::min<uint32_t>(16u, std::max<uint32_t>(8u, hw))));
        if (n_thr == 0u) n_thr = 1u;

        std::atomic<size_t> next_job{0u};
        auto worker = [&]() {
            for (;;) {
                size_t ji = next_job.fetch_add(1u, std::memory_order_relaxed);
                if (ji >= jobs.size()) break;
                const auto& j = jobs[ji];
                uint8_t* out_p = banks[j.bank].data() + j.bank_off;
                for (uint32_t tk = 0u; tk < kt; ++tk) {
                    for (uint32_t wi = 0u; wi < j.cur_w; ++wi) {
                        if (interleave_gu) {
                            uint32_t pair_base = j.g_n0 >> 1;
                            bool is_up = (wi >= 2u);
                            uint32_t tn = pair_base + (wi & 1u);
                            const MuseRowSeg* use_seg = is_up ? up_seg : segs;
                            m_pack_tile_fast_segs(use_seg, 1, n_in, static_cast<int>(tk), static_cast<int>(tn), is_bfp8, out_p);
                        } else {
                            m_pack_tile_fast_segs(segs, n_segs, n_in, static_cast<int>(tk), static_cast<int>(j.g_n0 + wi), is_bfp8, out_p);
                        }
                        out_p += tbytes;
                    }
                }
            }
        };

        std::vector<std::thread> thr;
        thr.reserve(n_thr);
        for (size_t t = 0u; t < n_thr; ++t) {
            thr.emplace_back(worker);
        }
        for (auto& t : thr) t.join();

        uint64_t total_bytes = 0u;
        auto words = m_stripe_8banks(banks, total_bytes);
        dst.n_out = eff_out;
        dst.n_in = n_in;
        dst.kt = kt;
        dst.nt = nt;
        dst.sub_w = sub_w;
        dst.tile_bytes = tbytes;
        dst.is_bfp8 = is_bfp8;
        dst.is_l1 = false;
        dst.total_bytes = total_bytes;
        for (uint32_t b = 0u; b < MUSE_N_BANKS; ++b) {
            dst.b_start_n[b] = b_start_n[b];
            dst.b_nt[b] = b_nt[b];
            dst.b_blks[b] = b_blks[b];
        }
        release_traces_for_alloc();
        dst.buf = m_make_dram(dev, total_bytes, MUSE_BANK_PAGE);
        rad_tt_shared_wake_and_touch(dev_id);
        auto& cq = dev->mesh_command_queue(0);
        distributed::EnqueueWriteMeshBuffer(cq, dst.buf, words, true);
        rad_tt_shared_add_dram_bytes(dst.buf->size());
        dst.loaded = true;
        return 0;
    }

    int upload_banked_dense(
        MuseDenseWeight& dst,
        const float* w_f32,
        const uint16_t* w_bf16,
        int n_out,
        int n_in,
        bool is_bfp8,
        uint32_t sub_w,
        bool interleave_gu = false,
        const float* w_up_f32 = nullptr,
        const uint16_t* w_up_bf16 = nullptr
    ) {
        MuseRowSeg seg0{w_f32, w_bf16, n_out};
        MuseRowSeg seg_up{w_up_f32, w_up_bf16, n_out};
        return upload_banked_dense_segs(dst, &seg0, 1, n_in, is_bfp8, sub_w, interleave_gu, interleave_gu ? &seg_up : nullptr);
    }

    int upload_lm_head_2stage(
        const float* w_f32,
        const uint16_t* w_bf16,
        int n_out,
        int n_in
    ) {
        const uint32_t kt = static_cast<uint32_t>((n_in + 31) / 32);
        const uint32_t nt = static_cast<uint32_t>((n_out + 31) / 32);
        const uint32_t sub_w = 4u;
        const uint32_t kt_hi = std::min<uint32_t>(32u, kt & ~15u);
        if (kt_hi == 0u || kt_hi >= kt) {
            return upload_banked_dense(lm_head, w_f32, w_bf16, n_out, n_in, false, sub_w);
        }
        const uint32_t kt_lo = kt - kt_hi;

        std::vector<double> tile_e(kt, 0.0);
        uint32_t hw = std::thread::hardware_concurrency();
        size_t n_thr = static_cast<size_t>(std::min<uint32_t>(16u, std::max<uint32_t>(8u, hw)));
        std::vector<std::vector<double>> thr_e(n_thr, std::vector<double>(kt, 0.0));
        {
            std::vector<std::thread> ts;
            ts.reserve(n_thr);
            for (size_t t = 0u; t < n_thr; ++t) {
                ts.emplace_back([&, t]() {
                    int r0 = static_cast<int>((static_cast<uint64_t>(n_out) * t) / n_thr);
                    int r1 = static_cast<int>((static_cast<uint64_t>(n_out) * (t + 1u)) / n_thr);
                    auto& te = thr_e[t];
                    for (int r = r0; r < r1; ++r) {
                        size_t ro = static_cast<size_t>(r) * static_cast<size_t>(n_in);
                        for (uint32_t tk = 0u; tk < kt; ++tk) {
                            int c0 = static_cast<int>(tk * 32u);
                            int c1 = std::min(n_in, c0 + 32);
                            double s = 0.0;
                            if (w_bf16) {
                                for (int c = c0; c < c1; ++c) {
                                    float v = m_bf16_to_f32(w_bf16[ro + static_cast<size_t>(c)]);
                                    s += static_cast<double>(v) * static_cast<double>(v);
                                }
                            } else {
                                for (int c = c0; c < c1; ++c) {
                                    float v = w_f32[ro + static_cast<size_t>(c)];
                                    s += static_cast<double>(v) * static_cast<double>(v);
                                }
                            }
                            te[tk] += s;
                        }
                    }
                });
            }
            for (auto& th : ts) th.join();
            for (size_t t = 0u; t < n_thr; ++t) {
                for (uint32_t tk = 0u; tk < kt; ++tk) tile_e[tk] += thr_e[t][tk];
            }
        }

        std::vector<uint32_t> order(kt);
        for (uint32_t tk = 0u; tk < kt; ++tk) order[tk] = tk;
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            return tile_e[a] > tile_e[b];
        });
        lm_tile_perm.resize(kt);
        for (uint32_t i = 0u; i < kt; ++i) {
            lm_tile_perm[i] = static_cast<uint8_t>(order[i]);
        }

        uint32_t b_start_n[8], b_nt[8], b_blks[8];
        m_compute_bank_layout(nt, sub_w, b_start_n, b_nt, b_blks);
        MuseRowSeg seg0{w_f32, w_bf16, n_out};

        struct PackJob2 {
            uint32_t bank;
            uint32_t g_n0;
            uint32_t cur_w;
            size_t hi_off;
            size_t lo_off;
        };
        std::array<std::vector<uint8_t>, 8> banks_hi;
        std::array<std::vector<uint8_t>, 8> banks_lo;
        std::vector<PackJob2> jobs;
        for (uint32_t b = 0u; b < MUSE_N_BANKS; ++b) {
            size_t hb = 0u;
            size_t lb = 0u;
            for (uint32_t bi = 0u; bi < b_blks[b]; ++bi) {
                uint32_t local_n = bi * sub_w;
                uint32_t cur_w = std::min(sub_w, b_nt[b] - local_n);
                jobs.push_back(PackJob2{b, b_start_n[b] + local_n, cur_w, hb, lb});
                hb += static_cast<size_t>(kt_hi) * cur_w * MUSE_TILE_BFP4;
                lb += static_cast<size_t>(kt_lo) * cur_w * 320u;
            }
            banks_hi[b].resize(hb);
            banks_lo[b].resize(lb);
        }

        size_t p_thr = std::min<size_t>(jobs.size(), n_thr);
        if (p_thr == 0u) p_thr = 1u;
        std::atomic<size_t> next_job{0u};
        auto pack_worker = [&]() {
            for (;;) {
                size_t ji = next_job.fetch_add(1u, std::memory_order_relaxed);
                if (ji >= jobs.size()) break;
                const auto& j = jobs[ji];
                uint8_t* hp = banks_hi[j.bank].data() + j.hi_off;
                for (uint32_t pi = 0u; pi < kt_hi; ++pi) {
                    int tk = static_cast<int>(lm_tile_perm[pi]);
                    for (uint32_t wi = 0u; wi < j.cur_w; ++wi) {
                        m_pack_tile_fast_segs(&seg0, 1, n_in, tk, static_cast<int>(j.g_n0 + wi), false, hp);
                        hp += MUSE_TILE_BFP4;
                    }
                }
                uint8_t* lp = banks_lo[j.bank].data() + j.lo_off;
                for (uint32_t pi = 0u; pi < kt_lo; ++pi) {
                    int tk = static_cast<int>(lm_tile_perm[kt_hi + pi]);
                    for (uint32_t wi = 0u; wi < j.cur_w; ++wi) {
                        m_pack_tile_bfp2_segs(&seg0, 1, n_in, tk, static_cast<int>(j.g_n0 + wi), lp);
                        lp += 320u;
                    }
                }
            }
        };
        std::vector<std::thread> pts;
        pts.reserve(p_thr);
        for (size_t t = 0u; t < p_thr; ++t) pts.emplace_back(pack_worker);
        for (auto& th : pts) th.join();

        uint64_t hi_bytes = 0u;
        uint64_t lo_bytes = 0u;
        auto hi_words = m_stripe_8banks(banks_hi, hi_bytes);
        auto lo_words = m_stripe_8banks(banks_lo, lo_bytes);

        auto fill_meta = [&](MuseDenseWeight& dst, uint32_t d_kt, uint32_t tbytes, uint64_t tot_b) {
            dst.n_out = n_out;
            dst.n_in = n_in;
            dst.kt = d_kt;
            dst.nt = nt;
            dst.sub_w = sub_w;
            dst.tile_bytes = tbytes;
            dst.is_bfp8 = false;
            dst.is_l1 = false;
            dst.total_bytes = tot_b;
            for (uint32_t b = 0u; b < MUSE_N_BANKS; ++b) {
                dst.b_start_n[b] = b_start_n[b];
                dst.b_nt[b] = b_nt[b];
                dst.b_blks[b] = b_blks[b];
            }
        };
        fill_meta(lm_head, kt, MUSE_TILE_BFP4, hi_bytes);
        fill_meta(lm_head_lo, kt_lo, 320u, lo_bytes);

        release_traces_for_alloc();
        lm_head.buf = m_make_dram(dev, hi_bytes, MUSE_BANK_PAGE);
        lm_head_lo.buf = m_make_dram(dev, lo_bytes, MUSE_BANK_PAGE);
        rad_tt_shared_wake_and_touch(dev_id);
        auto& cq = dev->mesh_command_queue(0);
        distributed::EnqueueWriteMeshBuffer(cq, lm_head.buf, hi_words, true);
        distributed::EnqueueWriteMeshBuffer(cq, lm_head_lo.buf, lo_words, true);
        rad_tt_shared_add_dram_bytes(lm_head.buf->size() + lm_head_lo.buf->size());
        lm_head.loaded = true;
        lm_head_lo.loaded = true;
        lm_head_2stage = true;
        lm_kt_hi = kt_hi;

        if (m_env_flag("RAD_TT_MUSE_LM_RESCORE", true)) {
            size_t cnt = static_cast<size_t>(n_out) * static_cast<size_t>(n_in);
            lm_host_bf16.resize(cnt);
            if (w_bf16) {
                std::memcpy(lm_host_bf16.data(), w_bf16, cnt * sizeof(uint16_t));
            } else {
                for (size_t i = 0u; i < cnt; ++i) lm_host_bf16[i] = m_f32_to_bf16(w_f32[i]);
            }
            lm_host_out = n_out;
            lm_host_in = n_in;
        }
        return 0;
    }

    int upload_vec_buf(MuseVecWeight& dst, const float* data, int n_elems) {
        uint32_t nt = static_cast<uint32_t>((n_elems + 31) / 32);
        auto tilized = m_tilize_1d_bcast(data, n_elems, nt);
        dst.n_elems = n_elems;
        dst.nt = nt;
        dst.host_f32.assign(data, data + n_elems);
        release_traces_for_alloc();
        dst.buf = m_make_dram(dev, static_cast<uint64_t>(nt) * MUSE_TILE_BF16, MUSE_TILE_BF16);
        std::vector<uint32_t> words(tilized.size() / 2u, 0u);
        std::memcpy(words.data(), tilized.data(), tilized.size() * 2u);
        rad_tt_shared_wake_and_touch(dev_id);
        auto& cq = dev->mesh_command_queue(0);
        distributed::EnqueueWriteMeshBuffer(cq, dst.buf, words, true);
        rad_tt_shared_add_dram_bytes(dst.buf->size());
        dst.loaded = true;
        return 0;
    }

    void write_embd_tokens(
        const int32_t* tok_ids,
        int n_tok,
        uint32_t mt,
        bool raw_embd = false,
        std::shared_ptr<distributed::MeshBuffer> dst_override = nullptr
    ) {
        if (!tok_ids || n_tok <= 0) return;
        const bool use_1t = (mt <= 1u);
        const uint32_t et = embd_tiles();
        const uint32_t active_mt = use_1t ? 1u : mt;
        auto& dst_buf = dst_override ? dst_override : (use_1t ? embd_in_1t_buf : x_buf);
        auto& stage = use_1t
            ? embd_stage_1t_ring[(embd_stage_1t_idx++) & 3u]
            : embd_stage_pf_ring[(embd_stage_pf_idx++) & 3u];
        const size_t active_bytes = static_cast<size_t>(active_mt) * et * MUSE_TILE_BF16;
        if (!tok_embd_host.empty() && tok_embd_vocab > 0) {
            uint16_t* dst_u16 = reinterpret_cast<uint16_t*>(stage.data());
            const int n_e = n_embd;
            const int vocab_lim = tok_embd_vocab;
            const bool exact_cols = ((n_e & 31) == 0);
            const uint32_t full_tm = static_cast<uint32_t>(n_tok) >> 5;
            if (!exact_cols || (n_tok & 31) != 0 || full_tm < active_mt) {
                const uint32_t zero_tm0 = exact_cols ? std::min(full_tm, active_mt) : 0u;
                const size_t off_b = static_cast<size_t>(zero_tm0) * et * MUSE_TILE_BF16;
                if (off_b < active_bytes) {
                    std::memset(reinterpret_cast<uint8_t*>(stage.data()) + off_b, 0, active_bytes - off_b);
                }
            }
            auto fill_tm_range = [&](uint32_t tm0, uint32_t tm1) {
                const int i0 = static_cast<int>(tm0 << 5);
                const int i1 = std::min<int>(n_tok, static_cast<int>(tm1 << 5));
                for (int i = i0; i < i1; ++i) {
                    const uint32_t tm = static_cast<uint32_t>(i) >> 5;
                    const uint32_t r = static_cast<uint32_t>(i) & 31u;
                    int32_t tok = tok_ids[i];
                    if (tok < 0 || tok >= vocab_lim) tok = 0;
                    const uint16_t* src_row = tok_embd_host.data() + static_cast<size_t>(tok) * static_cast<size_t>(n_e);
                    const float raw_scale = (raw_embd && static_cast<size_t>(tok) < tok_embd_rms.size()) ? tok_embd_rms[tok] : 1.0f;
                    const bool do_scale = (raw_embd && raw_scale != 1.0f);
                    const uint32_t face_lo = (r >> 4) << 1;
                    const uint32_t fr = r & 15u;
                    const uint32_t off0 = (face_lo << 8) + (fr << 4);
                    const uint32_t off1 = ((face_lo + 1u) << 8) + (fr << 4);
                    uint16_t* tm_base = dst_u16 + static_cast<size_t>(tm) * et * 1024u;
                    for (uint32_t td = 0u; td < et; ++td) {
                        const uint32_t col0 = td << 5;
                        uint16_t* tile_dst = tm_base + static_cast<size_t>(td) * 1024u;
                        if (!do_scale) {
                            if (col0 + 32u <= static_cast<uint32_t>(n_e)) {
                                std::memcpy(tile_dst + off0, src_row + col0, 32u);
                                std::memcpy(tile_dst + off1, src_row + col0 + 16u, 32u);
                            } else {
                                const uint32_t rem = (col0 < static_cast<uint32_t>(n_e)) ? (static_cast<uint32_t>(n_e) - col0) : 0u;
                                const uint32_t c0 = std::min<uint32_t>(rem, 16u);
                                const uint32_t c1 = (rem > 16u) ? std::min<uint32_t>(rem - 16u, 16u) : 0u;
                                if (c0 > 0u) std::memcpy(tile_dst + off0, src_row + col0, c0 * 2u);
                                if (c1 > 0u) std::memcpy(tile_dst + off1, src_row + col0 + 16u, c1 * 2u);
                            }
                        } else {
                            const uint32_t rem = (col0 < static_cast<uint32_t>(n_e)) ? (static_cast<uint32_t>(n_e) - col0) : 0u;
                            const uint32_t c0 = std::min<uint32_t>(rem, 16u);
                            const uint32_t c1 = (rem > 16u) ? std::min<uint32_t>(rem - 16u, 16u) : 0u;
                            for (uint32_t c = 0u; c < c0; ++c) {
                                tile_dst[off0 + c] = m_f32_to_bf16(m_bf16_to_f32(src_row[col0 + c]) * raw_scale);
                            }
                            for (uint32_t c = 0u; c < c1; ++c) {
                                tile_dst[off1 + c] = m_f32_to_bf16(m_bf16_to_f32(src_row[col0 + 16u + c]) * raw_scale);
                            }
                        }
                    }
                }
            };
            if (active_mt >= 8u) {
                uint32_t n_thr = std::min<uint32_t>(8u, active_mt);
                std::vector<std::thread> thr;
                thr.reserve(n_thr);
                for (uint32_t t = 0u; t < n_thr; ++t) {
                    uint32_t tm0 = (active_mt * t) / n_thr;
                    uint32_t tm1 = (active_mt * (t + 1u)) / n_thr;
                    thr.emplace_back(fill_tm_range, tm0, tm1);
                }
                for (auto& t : thr) t.join();
            } else {
                fill_tm_range(0u, active_mt);
            }
        } else {
            std::memset(stage.data(), 0, active_bytes);
        }
        auto& cq = dev->mesh_command_queue(0);
        distributed::EnqueueWriteMeshBuffer(cq, dst_buf, stage, false);
    }

    distributed::MeshWorkload wl_embed_muse(
        const std::shared_ptr<distributed::MeshBuffer>& dst_buf,
        uint32_t mt
    ) {
        const uint32_t et = embd_tiles();
        const uint32_t max_cores = grid_size.x * grid_size.y;
        const uint32_t col_splits = (mt * 2u <= max_cores && et >= 2u) ? 2u : 1u;
        const uint32_t n_row_groups = std::min<uint32_t>(mt, max_cores / col_splits);
        const uint32_t n_used = n_row_groups * col_splits;
        const uint32_t full_rows = n_used / grid_size.x;
        const uint32_t rem_cols = n_used % grid_size.x;
        std::set<CoreRange> rset;
        if (full_rows > 0u) {
            rset.insert(CoreRange(CoreCoord{0u, 0u}, CoreCoord{grid_size.x - 1u, full_rows - 1u}));
        }
        if (rem_cols > 0u) {
            rset.insert(CoreRange(CoreCoord{0u, full_rows}, CoreCoord{rem_cols - 1u, full_rows}));
        }
        CoreRangeSet crs(rset);
        Program prog = CreateProgram(*dev);
        const uint32_t pages_per_row = (et * 64u + MUSE_EMBD_PAGE_BYTES - 1u) / MUSE_EMBD_PAGE_BYTES;
        const uint32_t row_stride = pages_per_row * MUSE_EMBD_PAGE_BYTES;
        const uint32_t max_td = (et + col_splits - 1u) / col_splits;
        m_add_cb(prog, crs, tt::CBIndex::c_0, sizeof(MuseCtrlHeader), MUSE_CTRL_PAGE_BYTES, tt::DataFormat::UInt32);
        m_add_cb(prog, crs, tt::CBIndex::c_1, 4u * row_stride, MUSE_EMBD_PAGE_BYTES, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_2, max_td * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);

        std::vector<uint32_t> ct;
        TensorAccessorArgs(*ctrl_buf).append_to(ct);
        auto k = CreateKernel(prog, m_kpath("bh_muse/ops/embed_muse.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = ct, .opt_level = KernelBuildOptLevel::O3});

        const uint32_t base_tm = mt / n_row_groups;
        const uint32_t rem_tm = mt % n_row_groups;
        uint32_t cur_tm = 0u;
        for (uint32_t g = 0u; g < n_row_groups; ++g) {
            const uint32_t g_cnt = base_tm + ((g < rem_tm) ? 1u : 0u);
            uint32_t cur_td = 0u;
            for (uint32_t cs = 0u; cs < col_splits; ++cs) {
                const uint32_t td_cnt = (et / col_splits) + ((cs < (et % col_splits)) ? 1u : 0u);
                const uint32_t cid = g * col_splits + cs;
                CoreCoord c{cid % grid_size.x, cid / grid_size.x};
                SetRuntimeArgs(prog, k, c, {
                    static_cast<uint32_t>(ctrl_buf->address()),
                    static_cast<uint32_t>(tok_embd_lo_buf->address()),
                    static_cast<uint32_t>(tok_embd_hi_buf->address()),
                    tok_embd_half_vocab,
                    static_cast<uint32_t>(tok_embd_vocab),
                    static_cast<uint32_t>(dst_buf->address()),
                    cur_td,
                    td_cnt,
                    et,
                    cur_tm,
                    g_cnt
                });
                cur_td += td_cnt;
            }
            cur_tm += g_cnt;
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_fused_norm(
        const std::shared_ptr<distributed::MeshBuffer>& x_use,
        uint32_t mode,
        const std::shared_ptr<distributed::MeshBuffer>& post_w,
        const std::shared_ptr<distributed::MeshBuffer>& next_w,
        uint32_t mt,
        uint32_t tap_tile_off,
        const std::shared_ptr<distributed::MeshBuffer>& tap_dst = nullptr,
        const std::shared_ptr<distributed::MeshBuffer>& y_dst = nullptr,
        bool y_is_bfp8 = false,
        uint32_t single_tm = 0xFFFFFFFFu
    ) {
        const uint32_t tm_origin = (single_tm != 0xFFFFFFFFu) ? single_tm : 0u;
        if (single_tm != 0xFFFFFFFFu) {
            mt = 1u;
        }
        uint32_t et = embd_tiles();
        uint32_t n_parts = 1u;
        uint32_t n_row_groups = mt;
        const uint32_t max_cores = grid_size.x * grid_size.y;
        if (mt == 1u) {
            if (et >= 16u && grid_size.x >= 8u && grid_size.y >= 2u) {
                n_parts = 16u;
            } else if (et >= 8u && grid_size.x >= 8u) {
                n_parts = 8u;
            }
            n_row_groups = 1u;
        } else if (mt >= 8u && (et % 4u) == 0u && max_cores >= 4u) {
            n_parts = 4u;
            n_row_groups = std::min<uint32_t>(mt, max_cores / 4u);
        } else if (mt >= 16u && (mt * 3u) <= max_cores) {
            n_parts = 3u;
            n_row_groups = mt;
        }
        const bool use_part = (n_parts > 1u);
        Program prog = CreateProgram(*dev);

        CoreRangeSet all_cores;
        uint32_t max_local = et;
        std::vector<uint32_t> part_t0;
        std::vector<uint32_t> part_nl;
        uint32_t w1_tm = 0u, w2_tm = 0u;
        CoreRangeSet g1_tm, g2_tm;

        if (use_part) {
            uint32_t n_used = n_row_groups * n_parts;
            if (mt == 1u && n_parts == 16u) {
                all_cores = CoreRangeSet(CoreRange(CoreCoord{0u, 0u}, CoreCoord{7u, 1u}));
            } else if (mt == 1u && n_parts == 8u) {
                all_cores = CoreRangeSet(CoreRange(CoreCoord{0u, 0u}, CoreCoord{7u, 0u}));
            } else {
                uint32_t full_rows = n_used / grid_size.x;
                uint32_t rem_cols = n_used % grid_size.x;
                std::set<CoreRange> rset;
                if (full_rows > 0u) {
                    rset.insert(CoreRange(CoreCoord{0u, 0u}, CoreCoord{grid_size.x - 1u, full_rows - 1u}));
                }
                if (rem_cols > 0u) {
                    rset.insert(CoreRange(CoreCoord{0u, full_rows}, CoreCoord{rem_cols - 1u, full_rows}));
                }
                all_cores = CoreRangeSet(rset);
            }
            uint32_t base_l = et / n_parts;
            uint32_t rem_l = et % n_parts;
            uint32_t cur_t = 0u;
            max_local = 0u;
            for (uint32_t p = 0u; p < n_parts; ++p) {
                uint32_t nl = base_l + ((p < rem_l) ? 1u : 0u);
                part_t0.push_back(cur_t);
                part_nl.push_back(nl);
                if (nl > max_local) max_local = nl;
                cur_t += nl;
            }
        } else {
            auto [nc, ac, g1, g2, w1, w2] = split_work_to_cores(grid_size, mt);
            (void)nc;
            all_cores = ac;
            g1_tm = g1;
            g2_tm = g2;
            w1_tm = w1;
            w2_tm = w2;
        }

        uint32_t x_cb_tiles = (mode == 0u || use_part) ? max_local : 16u;
        uint32_t d_cb_tiles = (mode == 0u) ? 2u : max_local;
        uint32_t xn_cb_tiles = (mode == 0u) ? 2u : max_local;
        uint32_t io_cb_tiles = use_part ? max_local : 16u;
        m_add_cb(prog, all_cores, tt::CBIndex::c_0, x_cb_tiles * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, all_cores, tt::CBIndex::c_1, d_cb_tiles * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, all_cores, tt::CBIndex::c_2, io_cb_tiles * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, all_cores, tt::CBIndex::c_3, io_cb_tiles * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        const uint32_t y_tb = y_is_bfp8 ? MUSE_TILE_BFP8 : MUSE_TILE_BF16;
        const tt::DataFormat y_df = y_is_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Float16_b;
        m_add_cb(prog, all_cores, tt::CBIndex::c_16, io_cb_tiles * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, all_cores, tt::CBIndex::c_17, io_cb_tiles * y_tb, y_tb, y_df);
        m_add_cb(prog, all_cores, tt::CBIndex::c_24, 4u * 4096u, 4096u, tt::DataFormat::Float32);
        m_add_cb(prog, all_cores, tt::CBIndex::c_25, (use_part ? max_local : 8u) * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, all_cores, tt::CBIndex::c_26, xn_cb_tiles * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, all_cores, tt::CBIndex::c_27, 8u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, all_cores, tt::CBIndex::c_28, 2u * 4096u, 4096u, tt::DataFormat::Float32);
        m_add_cb(prog, all_cores, tt::CBIndex::c_29, n_parts * 4096u, 4096u, tt::DataFormat::Float32);
        m_add_cb(prog, all_cores, tt::CBIndex::c_30, MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, all_cores, tt::CBIndex::c_31, MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);

        uint32_t sem_arrived = 0u;
        uint32_t sem_ready = 0u;
        if (use_part) {
            sem_arrived = CreateSemaphore(prog, all_cores, 0u);
            sem_ready = CreateSemaphore(prog, all_cores, 0u);
        }

        const auto& pw_ref = post_w ? *post_w : *next_w;
        const auto& y_ref = y_dst ? *y_dst : *y_buf;
        const auto& tap_ref = tap_dst ? *tap_dst : (tap_buf ? *tap_buf : *x_use);
        std::vector<uint32_t> rct = {mode, n_parts};
        std::vector<uint32_t> wct = {mode, n_parts, y_tb};

        auto rd = CreateKernel(prog, m_kpath("bh_muse/ops/reader_muse_norm.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct, .opt_level = KernelBuildOptLevel::O3});
        auto wr = CreateKernel(prog, m_kpath("bh_muse/ops/writer_muse_norm.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct, .opt_level = KernelBuildOptLevel::O3});
        auto cp = CreateKernel(prog, m_kpath("bh_muse/ops/compute_muse_norm.cpp"), all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .fp32_dest_acc_en = true, .compile_args = {mode, n_parts, y_is_bfp8 ? 1u : 0u}, .opt_level = KernelBuildOptLevel::O3});

        uint32_t inv_dim_bits = m_f32_bits(1.0f / static_cast<float>(n_embd));
        uint32_t post_eps_bits = m_f32_bits(post_norm_eps);
        uint32_t pre_eps_bits = m_f32_bits(rms_eps);
        if (use_part) {
            uint32_t n_pk = (n_parts + 1u) >> 1;
            uint32_t base_tm = mt / n_row_groups;
            uint32_t rem_tm = mt % n_row_groups;
            uint32_t cur_tm = tm_origin;
            for (uint32_t g = 0u; g < n_row_groups; ++g) {
                uint32_t g_tm_cnt = base_tm + ((g < rem_tm) ? 1u : 0u);
                std::vector<CoreCoord> grp_cores(n_parts);
                std::vector<uint32_t> peer_pk(n_pk, 0u);
                for (uint32_t p = 0u; p < n_parts; ++p) {
                    if (mt == 1u) {
                        grp_cores[p] = CoreCoord{p & 7u, p >> 3};
                    } else {
                        uint32_t cid = g * n_parts + p;
                        grp_cores[p] = CoreCoord{cid % grid_size.x, cid / grid_size.x};
                    }
                    CoreCoord pc = dev->worker_core_from_logical_core(grp_cores[p]);
                    uint32_t xy = (static_cast<uint32_t>(pc.x) & 0xFFu) | ((static_cast<uint32_t>(pc.y) & 0xFFu) << 8);
                    peer_pk[p >> 1] |= (xy << ((p & 1u) << 4));
                }
                for (uint32_t p = 0u; p < n_parts; ++p) {
                    CoreCoord c = grp_cores[p];
                    SetRuntimeArgs(prog, rd, c, {
                        static_cast<uint32_t>(x_use->address()),
                        static_cast<uint32_t>(delta_buf->address()),
                        static_cast<uint32_t>(pw_ref.address()),
                        static_cast<uint32_t>(next_w->address()),
                        et, cur_tm, g_tm_cnt, part_t0[p], part_nl[p]
                    });
                    SetRuntimeArgs(prog, cp, c, {part_nl[p], g_tm_cnt, inv_dim_bits, post_eps_bits, pre_eps_bits, p, max_local});
                    std::vector<uint32_t> wargs = {
                        static_cast<uint32_t>(x_use->address()),
                        static_cast<uint32_t>(y_ref.address()),
                        static_cast<uint32_t>(tap_ref.address()),
                        tap_tile_off, et, cur_tm, g_tm_cnt, part_t0[p], part_nl[p], p,
                        sem_arrived, sem_ready
                    };
                    wargs.insert(wargs.end(), peer_pk.begin(), peer_pk.end());
                    SetRuntimeArgs(prog, wr, c, wargs);
                }
                cur_tm += g_tm_cnt;
            }
        } else {
            uint32_t off = tm_origin;
            for (const auto& [ranges, wpc] : {std::make_pair(g1_tm, w1_tm), std::make_pair(g2_tm, w2_tm)}) {
                if (!wpc) continue;
                for (const auto& r : ranges.ranges()) {
                    for (const auto& c : r) {
                        SetRuntimeArgs(prog, rd, c, {
                            static_cast<uint32_t>(x_use->address()),
                            static_cast<uint32_t>(delta_buf->address()),
                            static_cast<uint32_t>(pw_ref.address()),
                            static_cast<uint32_t>(next_w->address()),
                            et, off, wpc, 0u, et
                        });
                        SetRuntimeArgs(prog, cp, c, {et, wpc, inv_dim_bits, post_eps_bits, pre_eps_bits, 0u, et});
                        SetRuntimeArgs(prog, wr, c, {
                            static_cast<uint32_t>(x_use->address()),
                            static_cast<uint32_t>(y_ref.address()),
                            static_cast<uint32_t>(tap_ref.address()),
                            tap_tile_off, et, off, wpc, 0u, et, 0u, 0u, 0u
                        });
                        off += wpc;
                    }
                }
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_mm_dec(
        const MuseDenseWeight& w,
        const std::shared_ptr<distributed::MeshBuffer>& a,
        const std::shared_ptr<distributed::MeshBuffer>& c0,
        const std::shared_ptr<distributed::MeshBuffer>& c1,
        const std::shared_ptr<distributed::MeshBuffer>& c2,
        const std::shared_ptr<distributed::MeshBuffer>& c3,
        uint32_t act_mode,
        uint32_t tall,
        uint32_t cut1 = 0u,
        uint32_t cut2 = 0u,
        uint32_t cut3 = 0u
    ) {
        const uint32_t kt = w.kt;
        const uint32_t sub_w = w.sub_w;
        const uint32_t x_tb = (tall == 32u) ? 2048u : ((tall == 16u) ? 1024u : 512u);
        const bool cache_a = (static_cast<uint64_t>(kt) * x_tb <= 700000u);
        uint32_t max_bk = w.is_bfp8 ? 4u : 26u;
        uint32_t block_k = std::min<uint32_t>(kt, w.is_bfp8 ? 4u : 26u);
        if (!w.is_bfp8) {
            for (uint32_t cand = std::min<uint32_t>(kt, max_bk); cand >= 8u; --cand) {
                if ((kt % cand) == 0u && (((kt / cand) & 1u) == 0u)) {
                    block_k = cand;
                    break;
                }
            }
        }
        const tt::DataFormat b_df = w.is_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Bfp4_b;
        const uint32_t max_cores = grid_size.x * grid_size.y;
        uint32_t s_use_b[8] = {};
        uint32_t total_s_dec = 0u;
        for (uint32_t b = 0u; b < MUSE_N_BANKS; ++b) {
            if (w.b_blks[b] > 0u && w.b_nt[b] > 0u) {
                s_use_b[b] = 1u;
                ++total_s_dec;
            }
        }
        while (total_s_dec < max_cores) {
            uint32_t best_b = MUSE_N_BANKS;
            uint32_t best_max = 0u;
            uint32_t best_blks = 0u;
            for (uint32_t b = 0u; b < MUSE_N_BANKS; ++b) {
                if (s_use_b[b] == 0u || s_use_b[b] >= w.b_blks[b]) continue;
                uint32_t cur_max = (w.b_blks[b] + s_use_b[b] - 1u) / s_use_b[b];
                if (cur_max > best_max || (cur_max == best_max && w.b_blks[b] > best_blks)) {
                    best_max = cur_max;
                    best_blks = w.b_blks[b];
                    best_b = b;
                }
            }
            if (best_b >= MUSE_N_BANKS) break;
            ++s_use_b[best_b];
            ++total_s_dec;
        }

        struct SliceMeta { uint32_t bank_id; uint32_t n_tiles; uint32_t local_t; };
        std::vector<SliceMeta> slices;
        for (uint32_t b = 0u; b < MUSE_N_BANKS; ++b) {
            uint32_t n_blk = w.b_blks[b];
            uint32_t s_use = s_use_b[b];
            if (n_blk == 0u || w.b_nt[b] == 0u || s_use == 0u) continue;
            uint32_t base_s = n_blk / s_use;
            uint32_t rem_s = n_blk % s_use;
            uint32_t cur_lt = 0u;
            for (uint32_t s = 0u; s < s_use; ++s) {
                uint32_t sb = base_s + ((s < rem_s) ? 1u : 0u);
                uint32_t span = sb * sub_w;
                uint32_t avail = (w.b_nt[b] > cur_lt) ? (w.b_nt[b] - cur_lt) : 0u;
                uint32_t cnt = std::min(span, avail);
                if (cnt > 0u) {
                    slices.push_back(SliceMeta{b, cnt, cur_lt});
                }
                cur_lt += span;
            }
        }

        const uint32_t n_active = static_cast<uint32_t>(slices.size());
        uint32_t rect_w = std::min<uint32_t>(grid_size.x, n_active);
        uint32_t rect_h = (n_active + rect_w - 1u) / rect_w;
        const uint32_t rect_total = rect_w * rect_h;
        std::vector<uint8_t> taken(rect_total, 0u);
        std::vector<uint32_t> slot_pk(rect_total, 0u);
        uint32_t bank_turn[8] = {};
        for (uint32_t i = 0u; i < n_active; ++i) {
            const auto& sl = slices[i];
            CoreCoord ref = ((bank_turn[sl.bank_id]++ & 1u) != 0u) ? bank_core1[sl.bank_id] : bank_core0[sl.bank_id];
            uint32_t best_idx = 0u;
            int best_d = 1 << 30;
            for (uint32_t idx = 0u; idx < rect_total; ++idx) {
                if (taken[idx]) continue;
                int d = std::abs(static_cast<int>(idx % rect_w) - static_cast<int>(ref.x)) +
                        std::abs(static_cast<int>(idx / rect_w) - static_cast<int>(ref.y));
                if (d < best_d) {
                    best_d = d;
                    best_idx = idx;
                }
            }
            taken[best_idx] = 1u;
            slot_pk[best_idx] = (sl.bank_id & 0x7u) | ((sl.n_tiles & 0x3FFu) << 3) | (sl.local_t << 13);
        }
        if (slot_pk[0] == 0u) {
            for (uint32_t i = 1u; i < rect_total; ++i) {
                if (slot_pk[i] != 0u) { std::swap(slot_pk[0], slot_pk[i]); break; }
            }
        }

        Program prog = CreateProgram(*dev);
        CoreRangeSet crs(CoreRange(CoreCoord{0u, 0u}, CoreCoord{rect_w - 1u, rect_h - 1u}));
        constexpr uint32_t cb_w_slots = 4u;
        const uint32_t a_cb_tiles = cache_a ? kt : (2u * block_k);
        m_add_cb_tile(prog, crs, tt::CBIndex::c_0, a_cb_tiles * x_tb, x_tb, tt::DataFormat::Float16_b, tall, 32u);
        m_add_cb(prog, crs, tt::CBIndex::c_1, cb_w_slots * block_k * sub_w * w.tile_bytes, w.tile_bytes, b_df);
        m_add_cb(prog, crs, tt::CBIndex::c_2, cb_w_slots * block_k * sub_w * w.tile_bytes, w.tile_bytes, b_df);
        m_add_cb_tile(prog, crs, tt::CBIndex::c_16, 2u * sub_w * x_tb, x_tb, tt::DataFormat::Float16_b, tall, 32u);

        const bool use_mcast = cache_a && (rect_total > 1u);
        uint32_t sender_sem = 0u, recv_sem = 0u, valid_sem = 0u;
        if (use_mcast) {
            sender_sem = CreateSemaphore(prog, crs, 0u);
            recv_sem = CreateSemaphore(prog, crs, 0u);
            valid_sem = CreateSemaphore(prog, crs, 1u);
        }

        std::vector<uint32_t> rct = {use_mcast ? 1u : 0u, cb_w_slots, tall, cache_a ? 1u : 0u};
        std::vector<uint32_t> wct = {act_mode, cb_w_slots, tall};
        TensorAccessorArgs(*c0).append_to(wct);
        if (act_mode == 1u) {
            TensorAccessorArgs(*c1).append_to(wct);
            TensorAccessorArgs(*c2).append_to(wct);
            TensorAccessorArgs(*c3).append_to(wct);
        }

        auto rd = CreateKernel(prog, m_kpath("bh_muse/mm/reader_muse_mm_dec.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct, .opt_level = KernelBuildOptLevel::O3});
        auto wr = CreateKernel(prog, m_kpath("bh_muse/mm/writer_muse_mm_dec.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct, .opt_level = KernelBuildOptLevel::O3});
        auto cp = CreateKernel(prog, m_kpath("bh_muse/mm/compute_muse_mm_dec.cpp"), crs,
            ComputeConfig{.math_fidelity = w.is_bfp8 ? MathFidelity::HiFi2 : MathFidelity::LoFi, .compile_args = {act_mode, cache_a ? 1u : 0u}, .opt_level = KernelBuildOptLevel::O3});

        const uint32_t geom_pk = (rect_w << 16);
        auto pack_rect_xy = [&](CoreCoord lc0, CoreCoord lc1) -> uint32_t {
            CoreCoord p0 = dev->worker_core_from_logical_core(lc0);
            CoreCoord p1p = dev->worker_core_from_logical_core(lc1);
            uint32_t x0 = static_cast<uint32_t>(std::min(p0.x, p1p.x));
            uint32_t y0 = static_cast<uint32_t>(std::min(p0.y, p1p.y));
            uint32_t x1 = static_cast<uint32_t>(std::max(p0.x, p1p.x));
            uint32_t y1 = static_cast<uint32_t>(std::max(p0.y, p1p.y));
            return (x0 & 0xFFu) | ((y0 & 0xFFu) << 8) | ((x1 & 0xFFu) << 16) | ((y1 & 0xFFu) << 24);
        };

        std::vector<uint32_t> r_common = {
            static_cast<uint32_t>(a->address()),
            static_cast<uint32_t>(w.buf->address()),
            kt, sub_w, block_k, geom_pk
        };
        if (use_mcast) {
            CoreCoord c0_phys = dev->worker_core_from_logical_core(CoreCoord{0u, 0u});
            uint32_t sem_pk = (sender_sem & 0xFFu) | ((recv_sem & 0xFFu) << 8) | ((valid_sem & 0xFFu) << 16);
            uint32_t sender_pk = (static_cast<uint32_t>(c0_phys.x) & 0xFFu) |
                                 ((static_cast<uint32_t>(c0_phys.y) & 0xFFu) << 8) |
                                 ((rect_total - 1u) << 16);
            uint32_t r0_nd = (rect_w > 1u) ? (rect_w - 1u) : 0u;
            uint32_t r1_nd = (rect_h > 1u) ? (rect_w * (rect_h - 1u)) : 0u;
            uint32_t r0_xy = (r0_nd > 0u) ? pack_rect_xy(CoreCoord{1u, 0u}, CoreCoord{rect_w - 1u, 0u}) : 0u;
            uint32_t r1_xy = (r1_nd > 0u) ? pack_rect_xy(CoreCoord{0u, 1u}, CoreCoord{rect_w - 1u, rect_h - 1u}) : 0u;
            r_common.insert(r_common.end(), {sem_pk, sender_pk, r0_xy, r1_xy, (r0_nd & 0xFFFFu) | (r1_nd << 16)});
        }
        r_common.insert(r_common.end(), slot_pk.begin(), slot_pk.end());
        SetCommonRuntimeArgs(prog, rd, r_common);

        std::vector<uint32_t> w_common = {
            static_cast<uint32_t>(w.buf->address()),
            kt, sub_w, block_k, geom_pk,
            static_cast<uint32_t>(c0->address())
        };
        if (act_mode == 1u) {
            w_common.push_back(static_cast<uint32_t>(c1->address()));
            w_common.push_back(static_cast<uint32_t>(c2->address()));
            w_common.push_back(static_cast<uint32_t>(c3->address()));
            w_common.push_back(cut1);
            w_common.push_back(cut2);
            w_common.push_back(cut3);
        }
        w_common.push_back((w.b_start_n[0] & 0xFFFFu) | (w.b_start_n[1] << 16));
        w_common.push_back((w.b_start_n[2] & 0xFFFFu) | (w.b_start_n[3] << 16));
        w_common.push_back((w.b_start_n[4] & 0xFFFFu) | (w.b_start_n[5] << 16));
        w_common.push_back((w.b_start_n[6] & 0xFFFFu) | (w.b_start_n[7] << 16));
        w_common.insert(w_common.end(), slot_pk.begin(), slot_pk.end());
        SetCommonRuntimeArgs(prog, wr, w_common);

        std::vector<uint32_t> c_common = {kt, sub_w, block_k, geom_pk};
        std::vector<uint32_t> nt_pk((rect_total + 1u) / 2u, 0u);
        for (uint32_t i = 0u; i < rect_total; ++i) {
            uint32_t nt_i = (slot_pk[i] >> 3) & 0x3FFu;
            nt_pk[i >> 1] |= (nt_i << ((i & 1u) << 4));
        }
        c_common.insert(c_common.end(), nt_pk.begin(), nt_pk.end());
        SetCommonRuntimeArgs(prog, cp, c_common);

        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    static CoreRangeSet m_crs_from_vec(const std::vector<CoreCoord>& cores) {
        std::set<CoreRange> rs;
        for (const auto& c : cores) {
            rs.insert(CoreRange(c, c));
        }
        return CoreRangeSet(rs);
    }

    bool try_wl_mm_pf_ws(
        distributed::MeshWorkload& out_wl,
        const MuseDenseWeight& w,
        const std::shared_ptr<distributed::MeshBuffer>& a,
        const std::shared_ptr<distributed::MeshBuffer>& c0,
        const std::shared_ptr<distributed::MeshBuffer>& c1,
        const std::shared_ptr<distributed::MeshBuffer>& c2,
        const std::shared_ptr<distributed::MeshBuffer>& c3,
        uint32_t mt,
        uint32_t act_mode,
        uint32_t cut1,
        uint32_t cut2,
        uint32_t cut3,
        uint32_t nt1,
        uint32_t nt2,
        uint32_t nt3,
        bool a_is_bfp8,
        bool c_is_bfp8
    ) {
        if (mt < 4u || mt > (M_PREFILL_CHUNK / 32u) || w.nt == 0u) {
            return false;
        }
        const uint32_t ws_mt = (mt + 3u) & ~3u;
        const uint32_t gx = static_cast<uint32_t>(grid_size.x);
        const uint32_t gy = static_cast<uint32_t>(grid_size.y);
        if (gx < 11u || gy < 10u) {
            return false;
        }
        constexpr uint32_t GROUPS = 2u;
        const uint32_t group_rows = gy / GROUPS;
        const uint32_t group_sz = gx * group_rows;
        const uint32_t workers = group_sz - 1u;
        const uint32_t others = group_sz - 1u;
        const uint32_t m_grp = ws_mt / GROUPS;
        constexpr uint32_t STAGE = 4u;
        constexpr uint32_t slots = 4u;

        uint32_t columns = 4u;
        uint32_t rows = 2u;
        uint32_t strips = 1u;
        const bool use_pf_strips = m_env_flag("RAD_TT_MUSE_PF_STRIPS", true);
        const bool use_split_gu = m_env_flag("RAD_TT_MUSE_PF_SPLIT_GU", false);
        if (act_mode == 2u) {
            columns = 4u;
            rows = (use_split_gu || (m_grp % 2u) != 0u) ? 1u : 2u;
        } else if (act_mode == 0u && w.kt > 320u && use_pf_strips &&
                   (w.kt % 6u) == 0u && ((w.kt / 6u) % 26u) == 0u && (m_grp % 2u) == 0u &&
                   (w.nt <= workers * 4u)) {
            columns = 4u;
            rows = 1u;
            strips = 6u;
        } else if (w.kt > 320u) {
            columns = 2u;
            rows = ((m_grp % 4u) == 0u) ? 4u : (((m_grp % 2u) == 0u) ? 2u : 1u);
        } else {
            columns = 4u;
            rows = ((m_grp % 2u) == 0u) ? 2u : 1u;
        }
        if ((m_grp % rows) != 0u) {
            return false;
        }

        const uint32_t a_tb = a_is_bfp8 ? MUSE_TILE_BFP8 : MUSE_TILE_BF16;
        const tt::DataFormat a_df = a_is_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Float16_b;
        const uint32_t c_tb = c_is_bfp8 ? MUSE_TILE_BFP8 : MUSE_TILE_BF16;
        const tt::DataFormat c_df = c_is_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Float16_b;
        const tt::DataFormat b_df = w.is_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Bfp4_b;
        const uint32_t out_cols = (act_mode == 2u) ? (columns >> 1) : columns;
        const uint32_t turns = m_grp / rows;
        const uint32_t passes = (w.nt + workers * columns - 1u) / (workers * columns);
        if (passes == 0u || turns == 0u) {
            return false;
        }

        uint32_t block = 0u;
        uint32_t blocks = 0u;
        uint32_t hold = 0u;
        uint32_t w_blk_bytes = 0u;
        uint32_t cb_x_bytes = 0u;
        uint32_t cb_y_bytes = 2u * rows * out_cols * c_tb;
        uint32_t cb_sums_bytes = (strips > 1u) ? (turns * rows * columns * 4096u) : 0u;
        uint32_t cb_read_bytes = 0u;
        uint32_t joined = 1u;
        const uint32_t cands[3] = {26u, 16u, 8u};
        for (uint32_t ci = 0u; ci < 3u; ++ci) {
            uint32_t cand = cands[ci];
            if ((w.kt % cand) != 0u || (rows * cand) > 128u) continue;
            uint32_t blks = w.kt / cand;
            if ((blks % strips) != 0u) continue;
            uint32_t bps = blks / strips;
            uint32_t jnd = (rows == 1u && (bps & 1u) == 0u && (2u * rows * cand) <= 128u) ? 2u : 1u;
            uint32_t wb = cand * columns * w.tile_bytes;
            uint32_t cxb = slots * rows * cand * a_tb;
            uint32_t crb = STAGE * jnd * rows * cand * a_tb;
            uint32_t margin = (strips > 1u) ? 160000u : 180000u;
            if (cxb + cb_y_bytes + cb_sums_bytes + margin >= 1464000u) continue;
            if (cxb + crb + margin >= 1464000u) continue;
            uint32_t avail_w = 1464000u - margin - cxb - cb_y_bytes - cb_sums_bytes;
            uint32_t h = std::min<uint32_t>(passes * blks, avail_w / wb);
            if (h < bps) continue;
            block = cand;
            blocks = blks;
            hold = h;
            w_blk_bytes = wb;
            cb_x_bytes = cxb;
            cb_read_bytes = crb;
            joined = jnd;
            break;
        }
        if (block == 0u) {
            return false;
        }
        const uint32_t pace = std::max<uint32_t>(16u, (workers * columns * w.tile_bytes * block) / 340u);

        Program prog = CreateProgram(*dev);
        std::vector<CoreCoord> all_vec, roots_vec, workers_vec;
        all_vec.reserve(GROUPS * group_sz);
        roots_vec.reserve(GROUPS);
        workers_vec.reserve(GROUPS * workers);
        for (uint32_t g = 0u; g < GROUPS; ++g) {
            uint32_t y0 = g * group_rows;
            for (uint32_t i = 0u; i < group_sz; ++i) {
                CoreCoord lc{i % gx, y0 + i / gx};
                all_vec.push_back(lc);
                if (i == 0u) roots_vec.push_back(lc);
                else workers_vec.push_back(lc);
            }
        }
        CoreRangeSet all_crs = m_crs_from_vec(all_vec);
        CoreRangeSet roots_crs = m_crs_from_vec(roots_vec);
        CoreRangeSet workers_crs = m_crs_from_vec(workers_vec);

        m_add_cb(prog, all_crs, tt::CBIndex::c_0, cb_x_bytes, a_tb, a_df);
        m_add_cb(prog, workers_crs, tt::CBIndex::c_1, hold * w_blk_bytes, w.tile_bytes, b_df);
        m_add_cb(prog, workers_crs, tt::CBIndex::c_16, cb_y_bytes, c_tb, c_df);
        if (strips > 1u) {
            m_add_cb(prog, workers_crs, tt::CBIndex::c_24, cb_sums_bytes, 4096u, tt::DataFormat::Float32);
        }
        m_add_cb(prog, roots_crs, tt::CBIndex::c_2, cb_read_bytes, a_tb, a_df);

        uint32_t sem_there = CreateSemaphore(prog, all_crs, 0u);
        uint32_t sem_given = CreateSemaphore(prog, all_crs, 0u);
        uint32_t sem_used = CreateSemaphore(prog, all_crs, 0u);
        uint32_t sem_free[4] = {};
        for (uint32_t s = 0u; s < slots; ++s) {
            sem_free[s] = CreateSemaphore(prog, all_crs, 0u);
        }

        std::vector<uint32_t> root_rd_ct = {1u, w.kt, block, rows, turns, passes, slots, STAGE, joined, ws_mt, others, workers, a_tb, strips};
        std::vector<uint32_t> root_gv_ct = {0u, w.kt, block, rows, turns, passes, slots, STAGE, joined, ws_mt, others, workers, a_tb, strips};
        auto k_root_rd = CreateKernel(prog, m_kpath("bh_muse/mm/root_muse_pf_ws.cpp"), roots_crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = root_rd_ct, .opt_level = KernelBuildOptLevel::O3});
        auto k_root_gv = CreateKernel(prog, m_kpath("bh_muse/mm/root_muse_pf_ws.cpp"), roots_crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = root_gv_ct, .opt_level = KernelBuildOptLevel::O3});

        std::vector<uint32_t> wrk_rd_ct = {w.kt, block, rows, turns, passes, slots, ws_mt};
        std::vector<uint32_t> wrk_wr_ct = {w.kt, block, rows, columns, turns, passes, hold, ws_mt, w.nt, w.sub_w, w.tile_bytes, c_tb, act_mode, pace};
        auto k_wrk_rd = CreateKernel(prog, m_kpath("bh_muse/mm/reader_muse_pf_ws.cpp"), workers_crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wrk_rd_ct, .opt_level = KernelBuildOptLevel::O3});
        auto k_wrk_wr = CreateKernel(prog, m_kpath("bh_muse/mm/writer_muse_pf_ws.cpp"), workers_crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = wrk_wr_ct, .opt_level = KernelBuildOptLevel::O3});
        CreateKernel(prog, m_kpath("bh_muse/mm/compute_muse_pf_ws.cpp"), workers_crs,
            ComputeConfig{
                .math_fidelity = w.is_bfp8 ? MathFidelity::HiFi2 : MathFidelity::LoFi,
                .fp32_dest_acc_en = (strips > 1u),
                .dst_full_sync_en = false,
                .compile_args = {blocks, block, rows, columns, turns, passes, act_mode, strips},
                .opt_level = KernelBuildOptLevel::O3
            });

        const uint32_t c0_addr = static_cast<uint32_t>(c0->address());
        const uint32_t c1_addr = (act_mode == 1u && c1) ? static_cast<uint32_t>(c1->address()) : 0u;
        const uint32_t c2_addr = (act_mode == 1u && c2) ? static_cast<uint32_t>(c2->address()) : 0u;
        const uint32_t c3_addr = (act_mode == 1u && c3) ? static_cast<uint32_t>(c3->address()) : 0u;
        const uint32_t bs0 = (w.b_start_n[0] & 0xFFFFu) | (w.b_start_n[1] << 16);
        const uint32_t bs1 = (w.b_start_n[2] & 0xFFFFu) | (w.b_start_n[3] << 16);
        const uint32_t bs2 = (w.b_start_n[4] & 0xFFFFu) | (w.b_start_n[5] << 16);
        const uint32_t bs3 = (w.b_start_n[6] & 0xFFFFu) | (w.b_start_n[7] << 16);

        for (uint32_t g = 0u; g < GROUPS; ++g) {
            uint32_t y0 = g * group_rows;
            uint32_t y1 = y0 + group_rows - 1u;
            CoreCoord root_lc{0u, y0};
            CoreCoord root_phys = dev->worker_core_from_logical_core(root_lc);
            CoreCoord p0 = dev->worker_core_from_logical_core(CoreCoord{0u, y0});
            CoreCoord p1 = dev->worker_core_from_logical_core(CoreCoord{gx - 1u, y1});
            uint32_t mx0 = static_cast<uint32_t>(std::min(p0.x, p1.x));
            uint32_t my0 = static_cast<uint32_t>(std::min(p0.y, p1.y));
            uint32_t mx1 = static_cast<uint32_t>(std::max(p0.x, p1.x));
            uint32_t my1 = static_cast<uint32_t>(std::max(p0.y, p1.y));
            std::vector<uint32_t> root_rt = {
                static_cast<uint32_t>(a->address()),
                g * turns * rows,
                mx0, my0, mx1, my1,
                sem_there,
                sem_free[0], sem_free[1], sem_free[2], sem_free[3]
            };
            SetRuntimeArgs(prog, k_root_rd, root_lc, root_rt);
            SetRuntimeArgs(prog, k_root_gv, root_lc, root_rt);

            for (uint32_t wi = 0u; wi < workers; ++wi) {
                uint32_t idx = wi + 1u;
                uint32_t lx = idx % gx;
                uint32_t ly = y0 + idx / gx;
                CoreCoord lc{lx, ly};
                bool fed = (g > 0u);
                bool feeds = (g + 1u < GROUPS);
                CoreCoord prev_p = fed ? dev->worker_core_from_logical_core(CoreCoord{lx, ly - group_rows}) : CoreCoord{0u, 0u};
                CoreCoord next_p = feeds ? dev->worker_core_from_logical_core(CoreCoord{lx, ly + group_rows}) : CoreCoord{0u, 0u};

                SetRuntimeArgs(prog, k_wrk_rd, lc, {
                    static_cast<uint32_t>(root_phys.x),
                    static_cast<uint32_t>(root_phys.y),
                    sem_there,
                    sem_free[0], sem_free[1], sem_free[2], sem_free[3]
                });
                SetRuntimeArgs(prog, k_wrk_wr, lc, {
                    wi, g,
                    fed ? 1u : 0u, feeds ? 1u : 0u,
                    static_cast<uint32_t>(prev_p.x), static_cast<uint32_t>(prev_p.y),
                    static_cast<uint32_t>(next_p.x), static_cast<uint32_t>(next_p.y),
                    sem_given, sem_used,
                    static_cast<uint32_t>(w.buf->address()),
                    c0_addr, c1_addr, c2_addr, c3_addr,
                    cut1, cut2, cut3, nt1, nt2, nt3,
                    bs0, bs1, bs2, bs3
                });
            }
        }

        out_wl.add_program(dev_range, std::move(prog));
        return true;
    }

    distributed::MeshWorkload wl_mm_pf(
        const MuseDenseWeight& w,
        const std::shared_ptr<distributed::MeshBuffer>& a,
        const std::shared_ptr<distributed::MeshBuffer>& c0,
        const std::shared_ptr<distributed::MeshBuffer>& c1,
        const std::shared_ptr<distributed::MeshBuffer>& c2,
        const std::shared_ptr<distributed::MeshBuffer>& c3,
        uint32_t mt,
        uint32_t act_mode,
        uint32_t nt_out,
        uint32_t cut1 = 0u,
        uint32_t cut2 = 0u,
        uint32_t cut3 = 0u,
        uint32_t nt1 = 0u,
        uint32_t nt2 = 0u,
        uint32_t nt3 = 0u,
        bool a_is_bfp8 = false,
        bool c_is_bfp8 = false
    ) {
        {
            distributed::MeshWorkload ws_wl;
            if (try_wl_mm_pf_ws(ws_wl, w, a, c0, c1, c2, c3, mt, act_mode, cut1, cut2, cut3, nt1, nt2, nt3, a_is_bfp8, c_is_bfp8)) {
                return ws_wl;
            }
        }
        const uint32_t kt = w.kt;
        const uint32_t sub_w = w.sub_w;
        const uint32_t m_step = (act_mode == 2u) ? 2u : ((sub_w <= 2u) ? 4u : 2u);
        const tt::DataFormat b_df = w.is_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Bfp4_b;
        const uint32_t a_tb = a_is_bfp8 ? MUSE_TILE_BFP8 : MUSE_TILE_BF16;
        const tt::DataFormat a_df = a_is_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Float16_b;
        const uint32_t c_tb = c_is_bfp8 ? MUSE_TILE_BFP8 : MUSE_TILE_BF16;
        const tt::DataFormat c_df = c_is_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Float16_b;
        const uint32_t n_groups = 1u;
        const uint32_t max_grp_h = grid_size.y / n_groups;
        const uint32_t grp_cap = grid_size.x * max_grp_h;

        uint32_t s_use_b[8] = {};
        uint32_t total_s_pf = 0u;
        for (uint32_t b = 0u; b < MUSE_N_BANKS; ++b) {
            if (w.b_blks[b] > 0u && w.b_nt[b] > 0u) {
                s_use_b[b] = 1u;
                ++total_s_pf;
            }
        }
        while (total_s_pf < grp_cap) {
            uint32_t best_b = MUSE_N_BANKS;
            uint32_t best_max = 0u;
            uint32_t best_blks = 0u;
            for (uint32_t b = 0u; b < MUSE_N_BANKS; ++b) {
                if (s_use_b[b] == 0u || s_use_b[b] >= w.b_blks[b]) continue;
                uint32_t cur_max = (w.b_blks[b] + s_use_b[b] - 1u) / s_use_b[b];
                if (cur_max > best_max || (cur_max == best_max && w.b_blks[b] > best_blks)) {
                    best_max = cur_max;
                    best_blks = w.b_blks[b];
                    best_b = b;
                }
            }
            if (best_b >= MUSE_N_BANKS) break;
            ++s_use_b[best_b];
            ++total_s_pf;
        }

        struct SliceMeta { uint32_t bank_id; uint32_t n_tiles; uint32_t local_t; };
        std::vector<SliceMeta> slices;
        for (uint32_t b = 0u; b < MUSE_N_BANKS; ++b) {
            uint32_t n_blk = w.b_blks[b];
            uint32_t s_use = s_use_b[b];
            if (n_blk == 0u || w.b_nt[b] == 0u || s_use == 0u) continue;
            uint32_t base_s = n_blk / s_use;
            uint32_t rem_s = n_blk % s_use;
            uint32_t cur_lt = 0u;
            for (uint32_t s = 0u; s < s_use; ++s) {
                uint32_t sb = base_s + ((s < rem_s) ? 1u : 0u);
                uint32_t span = sb * sub_w;
                uint32_t avail = (w.b_nt[b] > cur_lt) ? (w.b_nt[b] - cur_lt) : 0u;
                uint32_t cnt = std::min(span, avail);
                if (cnt > 0u) {
                    slices.push_back(SliceMeta{b, cnt, cur_lt});
                }
                cur_lt += span;
            }
        }
        const uint32_t n_active = static_cast<uint32_t>(slices.size());
        uint32_t rect_w = std::min<uint32_t>(grid_size.x, n_active);
        uint32_t rect_h_grp = (n_active + rect_w - 1u) / rect_w;
        const uint32_t rect_total = rect_w * rect_h_grp;
        const uint32_t rect_h_all = rect_h_grp * n_groups;
        std::vector<uint8_t> taken(rect_total, 0u);
        std::vector<uint32_t> slot_pk(rect_total, 0u);
        uint32_t bank_turn[8] = {};
        for (uint32_t i = 0u; i < n_active; ++i) {
            const auto& sl = slices[i];
            CoreCoord ref = ((bank_turn[sl.bank_id]++ & 1u) != 0u) ? bank_core1[sl.bank_id] : bank_core0[sl.bank_id];
            uint32_t best_idx = 0u;
            int best_d = 1 << 30;
            for (uint32_t idx = 0u; idx < rect_total; ++idx) {
                if (taken[idx]) continue;
                int d = std::abs(static_cast<int>(idx % rect_w) - static_cast<int>(ref.x)) +
                        std::abs(static_cast<int>(idx / rect_w) - static_cast<int>(ref.y % std::max<uint32_t>(1u, rect_h_grp)));
                if (d < best_d) {
                    best_d = d;
                    best_idx = idx;
                }
            }
            taken[best_idx] = 1u;
            slot_pk[best_idx] = (sl.bank_id & 0x7u) | ((sl.n_tiles & 0x3FFu) << 3) | (sl.local_t << 13);
        }
        auto slot_blks = [&](uint32_t pk) -> uint32_t {
            uint32_t nt_s = (pk >> 3) & 0x3FFu;
            return (nt_s + sub_w - 1u) / sub_w;
        };
        uint32_t global_max_blks = 0u;
        for (uint32_t i = 0u; i < rect_total; ++i) {
            uint32_t nb = slot_blks(slot_pk[i]);
            if (nb > global_max_blks) {
                global_max_blks = nb;
            }
        }
        const bool use_mcast = (rect_total > 1u);
        const uint32_t a_slots = 4u;
        {
            uint32_t best_i = 0u;
            uint32_t best_b = slot_blks(slot_pk[0]);
            for (uint32_t i = 1u; i < rect_total; ++i) {
                uint32_t nb = slot_blks(slot_pk[i]);
                if (nb > best_b) {
                    best_b = nb;
                    best_i = i;
                }
            }
            if (best_i != 0u) {
                std::swap(slot_pk[0], slot_pk[best_i]);
            }
        }

        uint32_t w_l1 = kt * sub_w * w.tile_bytes;
        uint32_t out_slot_tiles = (act_mode == 2u) ? (m_step * 2u) : (m_step * sub_w);
        uint32_t out_l1 = 2u * out_slot_tiles * c_tb;
        uint32_t min_a_l1 = a_slots * m_step * 8u * a_tb;
        uint32_t w_bufs = (global_max_blks >= 2u && (2u * w_l1 + min_a_l1 + out_l1 + 180000u <= 1464000u)) ? 2u : 1u;
        uint32_t w_total_l1 = w_bufs * w_l1;
        uint32_t avail_a = (w_total_l1 + out_l1 + 180000u < 1464000u) ? (1464000u - 180000u - w_total_l1 - out_l1) : min_a_l1;
        uint32_t max_bk_l1 = std::max<uint32_t>(8u, avail_a / (a_slots * m_step * a_tb));
        uint32_t max_bk_trid = std::max<uint32_t>(8u, 128u / m_step);
        uint32_t max_bk = std::min<uint32_t>(kt, std::min<uint32_t>(max_bk_trid, max_bk_l1));
        uint32_t block_k = max_bk;
        for (uint32_t cand = max_bk; cand >= 8u; --cand) {
            if ((kt % cand) == 0u) {
                block_k = cand;
                break;
            }
        }

        Program prog = CreateProgram(*dev);
        CoreRangeSet crs(CoreRange(CoreCoord{0u, 0u}, CoreCoord{rect_w - 1u, rect_h_all - 1u}));
        m_add_cb(prog, crs, tt::CBIndex::c_0, a_slots * m_step * block_k * a_tb, a_tb, a_df);
        m_add_cb(prog, crs, tt::CBIndex::c_1, w_bufs * kt * sub_w * w.tile_bytes, w.tile_bytes, b_df);
        m_add_cb(prog, crs, tt::CBIndex::c_16, out_l1, c_tb, c_df);

        uint32_t recv_sem = 0u, there_sem = 0u;
        uint32_t free_sem[4] = {};
        if (use_mcast) {
            recv_sem = CreateSemaphore(prog, crs, 0u);
            there_sem = CreateSemaphore(prog, crs, 0u);
            for (uint32_t s = 0u; s < 4u; ++s) {
                free_sem[s] = CreateSemaphore(prog, crs, 0u);
            }
        }

        std::vector<uint32_t> rct = {act_mode, m_step, use_mcast ? 1u : 0u, a_slots, a_tb, n_groups};
        std::vector<uint32_t> wct = {act_mode, m_step, w_bufs, c_tb, n_groups};
        TensorAccessorArgs(*c0).append_to(wct);
        if (act_mode == 1u) {
            TensorAccessorArgs(*c1).append_to(wct);
            TensorAccessorArgs(*c2).append_to(wct);
            TensorAccessorArgs(*c3).append_to(wct);
        }
        auto rd = CreateKernel(prog, m_kpath("bh_muse/mm/reader_muse_mm_pf.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct, .opt_level = KernelBuildOptLevel::O3});
        auto wr = CreateKernel(prog, m_kpath("bh_muse/mm/writer_muse_mm_pf.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct, .opt_level = KernelBuildOptLevel::O3});
        auto cp = CreateKernel(prog, m_kpath("bh_muse/mm/compute_muse_mm_pf.cpp"), crs,
            ComputeConfig{.math_fidelity = w.is_bfp8 ? MathFidelity::HiFi2 : MathFidelity::LoFi, .compile_args = {act_mode, m_step, n_groups}, .opt_level = KernelBuildOptLevel::O3});

        auto pack_rect_xy = [&](CoreCoord lc0, CoreCoord lc1) -> uint32_t {
            CoreCoord p0 = dev->worker_core_from_logical_core(lc0);
            CoreCoord p1p = dev->worker_core_from_logical_core(lc1);
            uint32_t x0 = static_cast<uint32_t>(std::min(p0.x, p1p.x));
            uint32_t y0 = static_cast<uint32_t>(std::min(p0.y, p1p.y));
            uint32_t x1 = static_cast<uint32_t>(std::max(p0.x, p1p.x));
            uint32_t y1 = static_cast<uint32_t>(std::max(p0.y, p1p.y));
            return (x0 & 0xFFu) | ((y0 & 0xFFu) << 8) | ((x1 & 0xFFu) << 16) | ((y1 & 0xFFu) << 24);
        };

        uint32_t m_split = mt;
        uint32_t mt_pk = (mt & 0xFFFFu) | (m_split << 16);
        uint32_t geom_pk = (rect_w << 16) | (rect_h_grp << 24);
        std::vector<uint32_t> r_common = {
            static_cast<uint32_t>(a->address()),
            mt_pk, kt, sub_w, block_k, geom_pk, global_max_blks
        };
        if (use_mcast) {
            uint32_t sem_pk0 = (recv_sem & 0xFFu) | ((there_sem & 0xFFu) << 8);
            uint32_t sem_pk1 = (free_sem[0] & 0xFFu) | ((free_sem[1] & 0xFFu) << 8) |
                               ((free_sem[2] & 0xFFu) << 16) | ((free_sem[3] & 0xFFu) << 24);
            uint32_t r_right_nd = (rect_w > 1u) ? (rect_w - 1u) : 0u;
            uint32_t r_bot_nd = (rect_h_grp > 1u) ? (rect_w * (rect_h_grp - 1u)) : 0u;
            uint32_t nd_pk = (r_right_nd & 0xFFFFu) | (r_bot_nd << 16);
            CoreCoord ps = dev->worker_core_from_logical_core(CoreCoord{0u, 0u});
            uint32_t s_xy = (static_cast<uint32_t>(ps.x) & 0xFFu) | ((static_cast<uint32_t>(ps.y) & 0xFFu) << 8);
            uint32_t r_right_xy = (r_right_nd > 0u) ? pack_rect_xy(CoreCoord{1u, 0u}, CoreCoord{rect_w - 1u, 0u}) : 0u;
            uint32_t r_bot_xy = (r_bot_nd > 0u) ? pack_rect_xy(CoreCoord{0u, 1u}, CoreCoord{rect_w - 1u, rect_h_grp - 1u}) : 0u;
            r_common.insert(r_common.end(), {
                sem_pk0, sem_pk1, rect_total - 1u, nd_pk, s_xy, r_right_xy, r_bot_xy
            });
        }
        r_common.insert(r_common.end(), slot_pk.begin(), slot_pk.end());
        SetCommonRuntimeArgs(prog, rd, r_common);

        std::vector<uint32_t> w_common = {
            static_cast<uint32_t>(w.buf->address()),
            mt_pk, kt, sub_w, nt_out, geom_pk, static_cast<uint32_t>(c0->address())
        };
        if (act_mode == 1u) {
            w_common.insert(w_common.end(), {
                static_cast<uint32_t>(c1->address()),
                static_cast<uint32_t>(c2->address()),
                static_cast<uint32_t>(c3->address()),
                cut1, cut2, cut3, nt1, nt2, nt3
            });
        }
        w_common.push_back((w.b_start_n[0] & 0xFFFFu) | (w.b_start_n[1] << 16));
        w_common.push_back((w.b_start_n[2] & 0xFFFFu) | (w.b_start_n[3] << 16));
        w_common.push_back((w.b_start_n[4] & 0xFFFFu) | (w.b_start_n[5] << 16));
        w_common.push_back((w.b_start_n[6] & 0xFFFFu) | (w.b_start_n[7] << 16));
        w_common.insert(w_common.end(), slot_pk.begin(), slot_pk.end());
        SetCommonRuntimeArgs(prog, wr, w_common);

        std::vector<uint32_t> c_common = {mt_pk, kt, sub_w, block_k, geom_pk};
        std::vector<uint32_t> nt_pk((rect_total + 1u) / 2u, 0u);
        for (uint32_t i = 0u; i < rect_total; ++i) {
            uint32_t nt_i = (slot_pk[i] >> 3) & 0x3FFu;
            nt_pk[i >> 1] |= (nt_i << ((i & 1u) << 4));
        }
        c_common.insert(c_common.end(), nt_pk.begin(), nt_pk.end());
        SetCommonRuntimeArgs(prog, cp, c_common);

        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_muse_kv_prep(int seq_id, int layer_idx, uint32_t mt) {
        const auto& l = layers[layer_idx];
        const uint32_t is_swa = l.is_swa ? 1u : 0u;
        const uint32_t kvm = (is_swa == 0u) ? kv_mode_u32() : 0u;
        const uint32_t kv_tb = (kvm == 4u) ? MUSE_TILE_BFP4 : MUSE_TILE_BF16;
        const tt::DataFormat kv_df = (kvm == 4u) ? tt::DataFormat::Bfp4_b : tt::DataFormat::Float16_b;

        const uint32_t n_jobs = mt * 2u;
        const uint32_t n_workers = std::min<uint32_t>(n_jobs, grid_size.x * grid_size.y);
        const uint32_t rect_w = std::min<uint32_t>(grid_size.x, n_workers);
        const uint32_t rect_h = (n_workers + rect_w - 1u) / rect_w;
        Program prog = CreateProgram(*dev);
        CoreRangeSet crs(CoreRange(CoreCoord{0u, 0u}, CoreCoord{rect_w - 1u, rect_h - 1u}));

        m_add_cb(prog, crs, tt::CBIndex::c_0, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_1, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_2, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_3, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_4, 2u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_5, 1u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_16, 4u * kv_tb, kv_tb, kv_df);
        m_add_cb(prog, crs, tt::CBIndex::c_17, 4u * kv_tb, kv_tb, kv_df);
        m_add_cb(prog, crs, tt::CBIndex::c_24, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_25, 2u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_26, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_28, sizeof(MuseCtrlHeader), MUSE_CTRL_PAGE_BYTES, tt::DataFormat::UInt32);
        m_add_cb(prog, crs, tt::CBIndex::c_29, MUSE_CTRL_PAGE_BYTES, MUSE_CTRL_PAGE_BYTES, tt::DataFormat::UInt32);
        m_add_cb(prog, crs, tt::CBIndex::c_30, MUSE_KV_PAGE_TABLE_BYTES, MUSE_KV_PAGE_TABLE_BYTES, tt::DataFormat::UInt32);
        m_add_cb(prog, crs, tt::CBIndex::c_31, 8u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);

        const auto& sq = seqs[seq_id];
        const auto& kvpt_ref = sq.kv_page_table_buf ? *sq.kv_page_table_buf : *ctrl_buf;
        uint32_t swa_k_addr = (is_swa && l.swa_idx >= 0) ? static_cast<uint32_t>(sq.swa_k_rings[l.swa_idx]->address()) : 0u;
        uint32_t swa_v_addr = (is_swa && l.swa_idx >= 0) ? static_cast<uint32_t>(sq.swa_v_rings[l.swa_idx]->address()) : 0u;

        std::vector<uint32_t> rct = {is_swa, kvm};
        TensorAccessorArgs(*ctrl_buf).append_to(rct);
        TensorAccessorArgs(*k_buf).append_to(rct);
        TensorAccessorArgs(*v_buf).append_to(rct);
        TensorAccessorArgs(*l.k_norm.buf).append_to(rct);
        TensorAccessorArgs(*cos_sin_rope_buf).append_to(rct);
        TensorAccessorArgs(*fwht_h32_buf).append_to(rct);

        std::vector<uint32_t> wct = {is_swa, kvm};
        TensorAccessorArgs(*ctrl_buf).append_to(wct);
        TensorAccessorArgs(kvpt_ref).append_to(wct);

        auto rd = CreateKernel(prog, m_kpath("bh_muse/ops/reader_muse_kv_prep.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct, .opt_level = KernelBuildOptLevel::O3});
        auto wr = CreateKernel(prog, m_kpath("bh_muse/ops/writer_muse_kv_prep.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct, .opt_level = KernelBuildOptLevel::O3});
        auto cp = CreateKernel(prog, m_kpath("bh_muse/ops/compute_muse_kv_prep.cpp"), crs,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .fp32_dest_acc_en = true, .compile_args = {is_swa, kvm}, .opt_level = KernelBuildOptLevel::O3});

        SetCommonRuntimeArgs(prog, rd, {
            static_cast<uint32_t>(ctrl_buf->address()),
            static_cast<uint32_t>(k_buf->address()),
            static_cast<uint32_t>(v_buf->address()),
            static_cast<uint32_t>(l.k_norm.buf->address()),
            static_cast<uint32_t>(cos_sin_rope_buf->address()),
            static_cast<uint32_t>(fwht_h32_buf->address()),
            mt,
            rect_w,
            n_workers
        });
        SetCommonRuntimeArgs(prog, cp, {m_f32_bits(rms_eps), mt, rect_w, n_workers});
        SetCommonRuntimeArgs(prog, wr, {
            static_cast<uint32_t>(ctrl_buf->address()),
            static_cast<uint32_t>(kvpt_ref.address()),
            swa_k_addr,
            swa_v_addr,
            static_cast<uint32_t>(std::max(0, l.glob_idx)),
            mt,
            rect_w,
            n_workers
        });

        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_muse_attn(int seq_id, int layer_idx, uint32_t mt, bool is_multi, uint32_t pf_splits = 0u, uint32_t multi_splits = 0u) {
        const auto& l = layers[layer_idx];
        const uint32_t is_swa = l.is_swa ? 1u : 0u;
        const uint32_t kvm = (is_swa == 0u) ? kv_mode_u32() : 0u;
        const uint32_t kv_tb = (kvm == 4u) ? MUSE_TILE_BFP4 : MUSE_TILE_BF16;
        const tt::DataFormat kv_df = (kvm == 4u) ? tt::DataFormat::Bfp4_b : tt::DataFormat::Float16_b;

        const uint32_t total_splits = (pf_splits > 1u) ? pf_splits : ((multi_splits > 1u) ? multi_splits : 1u);
        const uint32_t n_cores = 32u * total_splits;
        uint32_t rect_w = std::min<uint32_t>(grid_size.x, (total_splits > 1u) ? grid_size.x : 8u);
        uint32_t rect_h = (n_cores + rect_w - 1u) / rect_w;
        Program prog = CreateProgram(*dev);
        CoreRangeSet crs(CoreRange(CoreCoord{0u, 0u}, CoreCoord{rect_w - 1u, rect_h - 1u}));

        m_add_cb(prog, crs, tt::CBIndex::c_0, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_1, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_2, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_3, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_4, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_5, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_6, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_7, 2u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_8, 8u * kv_tb, kv_tb, kv_df);
        m_add_cb(prog, crs, tt::CBIndex::c_9, 8u * kv_tb, kv_tb, kv_df);
        m_add_cb(prog, crs, tt::CBIndex::c_10, 2u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_11, 1u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_12, 2u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_13, 2u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_14, MUSE_KV_PAGE_TABLE_BYTES, MUSE_KV_PAGE_TABLE_BYTES, tt::DataFormat::UInt32);
        m_add_cb(prog, crs, tt::CBIndex::c_16, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_17, 4u * kv_tb, kv_tb, kv_df);
        m_add_cb(prog, crs, tt::CBIndex::c_18, 4u * kv_tb, kv_tb, kv_df);
        m_add_cb(prog, crs, tt::CBIndex::c_19, 8u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_20, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_21, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_22, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_23, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_24, 2u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_25, 2u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_26, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_27, 2u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_28, sizeof(MuseCtrlHeader), MUSE_CTRL_PAGE_BYTES, tt::DataFormat::UInt32);
        m_add_cb(prog, crs, tt::CBIndex::c_29, MUSE_KV_PAGE_TABLE_BYTES, MUSE_KV_PAGE_TABLE_BYTES, tt::DataFormat::UInt32);
        m_add_cb(prog, crs, tt::CBIndex::c_30, 8u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_31, 8u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);

        uint32_t sem_kv_ready = CreateSemaphore(prog, crs, 0u);
        const auto& sq = seqs[seq_id];
        const bool swa_multi = (is_swa != 0u && is_multi && multi_swapt_buf);
        const auto& kvpt_ref = swa_multi
            ? *multi_swapt_buf
            : (is_multi && multi_kvpt_buf ? *multi_kvpt_buf : (sq.kv_page_table_buf ? *sq.kv_page_table_buf : *ctrl_buf));
        uint32_t swa_k_addr = (is_swa && !swa_multi && l.swa_idx >= 0) ? static_cast<uint32_t>(sq.swa_k_rings[l.swa_idx]->address()) : 0u;
        uint32_t swa_v_addr = (is_swa && !swa_multi && l.swa_idx >= 0) ? static_cast<uint32_t>(sq.swa_v_rings[l.swa_idx]->address()) : 0u;
        uint32_t layer_pt_idx = swa_multi
            ? static_cast<uint32_t>(std::max(0, l.swa_idx))
            : static_cast<uint32_t>(std::max(0, l.glob_idx));

        std::vector<uint32_t> rct = {is_swa, kvm, pf_splits, multi_splits};
        TensorAccessorArgs(*ctrl_buf).append_to(rct);
        TensorAccessorArgs(*q_buf).append_to(rct);
        TensorAccessorArgs(*gate_buf).append_to(rct);
        TensorAccessorArgs(*k_buf).append_to(rct);
        TensorAccessorArgs(*v_buf).append_to(rct);
        TensorAccessorArgs(*l.q_norm.buf).append_to(rct);
        TensorAccessorArgs(*l.k_norm.buf).append_to(rct);
        TensorAccessorArgs(*cos_sin_rope_buf).append_to(rct);
        TensorAccessorArgs(kvpt_ref).append_to(rct);
        TensorAccessorArgs(*fwht_h32_buf).append_to(rct);

        std::vector<uint32_t> wct = {is_swa, kvm, pf_splits, multi_splits};
        TensorAccessorArgs(*attn_out_buf).append_to(wct);
        TensorAccessorArgs(kvpt_ref).append_to(wct);
        TensorAccessorArgs(*tree_k_buf).append_to(wct);
        TensorAccessorArgs(*tree_v_buf).append_to(wct);

        auto rd = CreateKernel(prog, m_kpath("bh_muse/ops/reader_muse_attn.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct, .opt_level = KernelBuildOptLevel::O3});
        auto wr = CreateKernel(prog, m_kpath("bh_muse/ops/writer_muse_attn.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct, .opt_level = KernelBuildOptLevel::O3});
        auto cp = CreateKernel(prog, m_kpath("bh_muse/ops/compute_muse_attn.cpp"), crs,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .fp32_dest_acc_en = true, .compile_args = {is_swa, kvm, pf_splits, multi_splits}, .opt_level = KernelBuildOptLevel::O3});

        SetCommonRuntimeArgs(prog, rd, {
            static_cast<uint32_t>(ctrl_buf->address()),
            static_cast<uint32_t>(q_buf->address()),
            static_cast<uint32_t>(gate_buf->address()),
            static_cast<uint32_t>(k_buf->address()),
            static_cast<uint32_t>(v_buf->address()),
            static_cast<uint32_t>(l.q_norm.buf->address()),
            static_cast<uint32_t>(l.k_norm.buf->address()),
            static_cast<uint32_t>(cos_sin_rope_buf->address()),
            static_cast<uint32_t>(kvpt_ref.address()),
            static_cast<uint32_t>(fwht_h32_buf->address()),
            swa_k_addr,
            swa_v_addr,
            static_cast<uint32_t>(swa_window),
            layer_pt_idx,
            std::max(1u, n_glob_layers),
            mt,
            static_cast<uint32_t>(sync_l1_buf->address()),
            sem_kv_ready,
            rect_w
        });

        SetCommonRuntimeArgs(prog, cp, {
            m_f32_bits(rms_eps),
            static_cast<uint32_t>(sync_l1_buf->address()),
            mt,
            rect_w
        });

        std::vector<uint32_t> w_common = {
            static_cast<uint32_t>(attn_out_buf->address()),
            static_cast<uint32_t>(kvpt_ref.address()),
            swa_k_addr,
            swa_v_addr,
            layer_pt_idx,
            std::max(1u, n_glob_layers),
            mt,
            static_cast<uint32_t>(sync_l1_buf->address()),
            sem_kv_ready,
            rect_w,
            static_cast<uint32_t>(tree_k_buf->address()),
            static_cast<uint32_t>(tree_v_buf->address()),
            static_cast<uint32_t>(layer_idx)
        };
        std::vector<uint32_t> peer_pk(16u, 0u);
        for (uint32_t ph = 0u; ph < 32u; ++ph) {
            uint32_t pcid = (multi_splits > 1u) ? (ph * multi_splits) : ph;
            CoreCoord pc = dev->worker_core_from_logical_core(CoreCoord{pcid % rect_w, pcid / rect_w});
            uint32_t xy = (static_cast<uint32_t>(pc.x) & 0xFFu) | ((static_cast<uint32_t>(pc.y) & 0xFFu) << 8);
            peer_pk[ph >> 1] |= (xy << ((ph & 1u) << 4));
        }
        w_common.insert(w_common.end(), peer_pk.begin(), peer_pk.end());
        SetCommonRuntimeArgs(prog, wr, w_common);

        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_muse_attn_pf(
        int seq_id,
        int layer_idx,
        uint32_t mt,
        bool out_is_bfp8 = false
    ) {
        const auto& l = layers[layer_idx];
        const uint32_t is_swa = l.is_swa ? 1u : 0u;
        const uint32_t kvm = (is_swa == 0u) ? kv_mode_u32() : 0u;
        const uint32_t kv_tb = (kvm == 4u) ? MUSE_TILE_BFP4 : MUSE_TILE_BF16;
        const tt::DataFormat kv_df = (kvm == 4u) ? tt::DataFormat::Bfp4_b : tt::DataFormat::Float16_b;
        const uint32_t out_tb = out_is_bfp8 ? MUSE_TILE_BFP8 : MUSE_TILE_BF16;
        const tt::DataFormat out_df = out_is_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Float16_b;
        const auto& out_dst = (out_is_bfp8 && attn_out_pf_buf) ? attn_out_pf_buf : attn_out_buf;

        const uint32_t total_jobs = mt * 4u;
        const uint32_t max_cores = grid_size.x * grid_size.y;
        const uint32_t n_workers = std::min<uint32_t>(total_jobs, max_cores);
        uint32_t rect_w = std::min<uint32_t>(grid_size.x, n_workers);
        uint32_t rect_h = (n_workers + rect_w - 1u) / rect_w;
        Program prog = CreateProgram(*dev);
        CoreRangeSet crs(CoreRange(CoreCoord{0u, 0u}, CoreCoord{rect_w - 1u, rect_h - 1u}));

        m_add_cb(prog, crs, tt::CBIndex::c_0, 32u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_1, 32u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_2, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_3, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_4, 2u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_5, 8u * kv_tb, kv_tb, kv_df);
        m_add_cb(prog, crs, tt::CBIndex::c_6, 8u * kv_tb, kv_tb, kv_df);
        m_add_cb(prog, crs, tt::CBIndex::c_8, 32u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_9, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_10, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_11, 8u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_12, 8u * 4096u, 4096u, tt::DataFormat::Float32);
        m_add_cb(prog, crs, tt::CBIndex::c_15, 32u * 4096u, 4096u, tt::DataFormat::Float32);
        m_add_cb(prog, crs, tt::CBIndex::c_16, 32u * out_tb, out_tb, out_df);
        m_add_cb(prog, crs, tt::CBIndex::c_24, 2u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_25, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_26, 2u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_28, sizeof(MuseCtrlHeader), MUSE_CTRL_PAGE_BYTES, tt::DataFormat::UInt32);
        m_add_cb(prog, crs, tt::CBIndex::c_29, MUSE_KV_PAGE_TABLE_BYTES, MUSE_KV_PAGE_TABLE_BYTES, tt::DataFormat::UInt32);
        m_add_cb(prog, crs, tt::CBIndex::c_31, 8u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);

        const auto& sq = seqs[seq_id];
        const auto& kvpt_ref = sq.kv_page_table_buf ? *sq.kv_page_table_buf : *ctrl_buf;
        uint32_t swa_k_addr = (is_swa && l.swa_idx >= 0) ? static_cast<uint32_t>(sq.swa_k_rings[l.swa_idx]->address()) : 0u;
        uint32_t swa_v_addr = (is_swa && l.swa_idx >= 0) ? static_cast<uint32_t>(sq.swa_v_rings[l.swa_idx]->address()) : 0u;
        uint32_t layer_pt_idx = static_cast<uint32_t>(std::max(0, l.glob_idx));

        std::vector<uint32_t> rct = {is_swa, kvm};
        TensorAccessorArgs(*ctrl_buf).append_to(rct);
        TensorAccessorArgs(kvpt_ref).append_to(rct);

        auto rd = CreateKernel(prog, m_kpath("bh_muse/ops/reader_muse_attn_pf.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct, .opt_level = KernelBuildOptLevel::O3});
        auto wr = CreateKernel(prog, m_kpath("bh_muse/ops/writer_muse_attn_pf.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = {out_tb}, .opt_level = KernelBuildOptLevel::O3});
        auto cp = CreateKernel(prog, m_kpath("bh_muse/ops/compute_muse_attn_pf.cpp"), crs,
            ComputeConfig{.math_fidelity = MathFidelity::LoFi, .fp32_dest_acc_en = true, .compile_args = {is_swa, kvm, out_is_bfp8 ? 1u : 0u}, .opt_level = KernelBuildOptLevel::O3});

        SetCommonRuntimeArgs(prog, rd, {
            static_cast<uint32_t>(ctrl_buf->address()),
            static_cast<uint32_t>(q_buf->address()),
            static_cast<uint32_t>(gate_buf->address()),
            static_cast<uint32_t>(l.q_norm.buf->address()),
            static_cast<uint32_t>(cos_sin_rope_buf->address()),
            static_cast<uint32_t>(kvpt_ref.address()),
            static_cast<uint32_t>(fwht_h32_buf->address()),
            swa_k_addr,
            swa_v_addr,
            static_cast<uint32_t>(swa_window),
            layer_pt_idx,
            mt,
            static_cast<uint32_t>(sync_l1_buf->address()),
            rect_w,
            n_workers
        });
        SetCommonRuntimeArgs(prog, cp, {
            m_f32_bits(rms_eps),
            static_cast<uint32_t>(sync_l1_buf->address()),
            mt,
            rect_w,
            n_workers
        });
        SetCommonRuntimeArgs(prog, wr, {
            static_cast<uint32_t>(out_dst->address()),
            mt,
            rect_w,
            n_workers
        });

        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_lm_head8(
        const MuseDenseWeight& lw,
        const std::shared_ptr<distributed::MeshBuffer>& a,
        uint32_t m_rows,
        uint32_t eff_vocab,
        bool top1_only,
        uint32_t tall
    ) {
        const bool two_stage = (lm_head_2stage && (&lw == &lm_head) && lm_head_lo.loaded && lm_kt_hi > 0u && lm_tile_perm.size() == lw.kt);
        const uint32_t kt = lw.kt;
        const uint32_t sub_w = lw.sub_w;
        const uint32_t x_tb = (tall == 32u) ? 2048u : ((tall == 16u) ? 1024u : 512u);
        const uint32_t block_k = std::min<uint32_t>(kt, lw.is_bfp8 ? 4u : 8u);
        const tt::DataFormat b_df = lw.is_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Bfp4_b;
        const uint32_t max_s = std::max<uint32_t>(1u, std::min<uint32_t>(13u, (grid_size.x * grid_size.y) / MUSE_N_BANKS));

        struct LmSlice { uint32_t bank_id; uint32_t n_tiles; uint32_t local_t; };
        std::vector<LmSlice> slices;
        for (uint32_t b = 0u; b < MUSE_N_BANKS; ++b) {
            uint32_t n_blk = lw.b_blks[b];
            if (n_blk == 0u || lw.b_nt[b] == 0u) continue;
            uint32_t s_use = std::min<uint32_t>(n_blk, max_s);
            uint32_t base_s = n_blk / s_use;
            uint32_t rem_s = n_blk % s_use;
            uint32_t cur_lt = 0u;
            for (uint32_t s = 0u; s < s_use; ++s) {
                uint32_t sb = base_s + ((s < rem_s) ? 1u : 0u);
                uint32_t span = sb * sub_w;
                uint32_t avail = (lw.b_nt[b] > cur_lt) ? (lw.b_nt[b] - cur_lt) : 0u;
                uint32_t cnt = std::min(span, avail);
                if (cnt > 0u) slices.push_back(LmSlice{b, cnt, cur_lt});
                cur_lt += span;
            }
        }
        const uint32_t n_active = static_cast<uint32_t>(slices.size());
        uint32_t rect_w = std::min<uint32_t>(grid_size.x, n_active);
        uint32_t rect_h = (n_active + rect_w - 1u) / rect_w;
        const uint32_t rect_total = rect_w * rect_h;
        std::vector<uint8_t> taken(rect_total, 0u);
        std::vector<uint32_t> slot_pk(rect_total, 0u);
        uint32_t bank_turn[8] = {};
        for (uint32_t i = 0u; i < n_active; ++i) {
            const auto& sl = slices[i];
            CoreCoord ref = ((bank_turn[sl.bank_id]++ & 1u) != 0u) ? bank_core1[sl.bank_id] : bank_core0[sl.bank_id];
            uint32_t best_idx = 0u;
            int best_d = 1 << 30;
            for (uint32_t idx = 0u; idx < rect_total; ++idx) {
                if (taken[idx]) continue;
                int d = std::abs(static_cast<int>(idx % rect_w) - static_cast<int>(ref.x)) +
                        std::abs(static_cast<int>(idx / rect_w) - static_cast<int>(ref.y));
                if (d < best_d) {
                    best_d = d;
                    best_idx = idx;
                }
            }
            taken[best_idx] = 1u;
            slot_pk[best_idx] = (sl.bank_id & 0x7u) | ((sl.n_tiles & 0xFFFu) << 3) | ((sl.local_t & 0xFFFu) << 15);
        }
        if (slot_pk[0] == 0u) {
            for (uint32_t i = 1u; i < rect_total; ++i) {
                if (slot_pk[i] != 0u) {
                    std::swap(slot_pk[0], slot_pk[i]);
                    break;
                }
            }
        }

        Program p1 = CreateProgram(*dev);
        CoreRangeSet crs(CoreRange(CoreCoord{0u, 0u}, CoreCoord{rect_w - 1u, rect_h - 1u}));
        const uint32_t slot_stride = top1_only
            ? ((tall == 32u) ? 512u : ((tall == 16u) ? 256u : 128u))
            : ((tall == 32u) ? 6144u : ((tall == 16u) ? 3072u : 1536u));
        const uint32_t out_lm_bytes = top1_only ? 128u : static_cast<uint32_t>(sizeof(MuseLmHeadOut));
        m_add_cb_tile(p1, crs, tt::CBIndex::c_0, kt * x_tb, x_tb, tt::DataFormat::Float16_b, tall, 32u);
        m_add_cb(p1, crs, tt::CBIndex::c_1, 2u * block_k * sub_w * lw.tile_bytes, lw.tile_bytes, b_df);
        m_add_cb(p1, crs, tt::CBIndex::c_2, 2u * block_k * sub_w * lw.tile_bytes, lw.tile_bytes, b_df);
        if (two_stage) {
            m_add_cb(p1, crs, tt::CBIndex::c_3, 2u * block_k * sub_w * 320u, 320u, tt::DataFormat::Bfp4_b);
            m_add_cb(p1, crs, tt::CBIndex::c_4, 2u * block_k * sub_w * 320u, 320u, tt::DataFormat::Bfp4_b);
        }
        m_add_cb_tile(p1, crs, tt::CBIndex::c_16, 2u * sub_w * x_tb, x_tb, tt::DataFormat::Float16_b, tall, 32u);
        m_add_cb(p1, crs, tt::CBIndex::c_17, slot_stride, slot_stride, tt::DataFormat::UInt32);
        m_add_cb(p1, crs, tt::CBIndex::c_18, rect_total * slot_stride, slot_stride, tt::DataFormat::UInt32);
        m_add_cb(p1, crs, tt::CBIndex::c_19, out_lm_bytes, out_lm_bytes, tt::DataFormat::UInt32);

        const uint32_t sem_done = CreateSemaphore(p1, crs, 0u);
        const bool use_mcast = (rect_total > 1u);
        uint32_t sender_sem = 0u, recv_sem = 0u, valid_sem = 0u;
        if (use_mcast) {
            sender_sem = CreateSemaphore(p1, crs, 0u);
            recv_sem = CreateSemaphore(p1, crs, 0u);
            valid_sem = CreateSemaphore(p1, crs, 1u);
        }

        std::vector<uint32_t> rct = {use_mcast ? 1u : 0u, tall, two_stage ? 1u : 0u};
        std::vector<uint32_t> wct = {top1_only ? 1u : 0u, tall, two_stage ? 1u : 0u};
        TensorAccessorArgs(*lm_out_buf).append_to(wct);

        auto rd = CreateKernel(p1, m_kpath("bh_muse/mm/reader_muse_lm_head.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct, .opt_level = KernelBuildOptLevel::O3});
        auto wr = CreateKernel(p1, m_kpath("bh_muse/mm/writer_muse_lm_head.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct, .opt_level = KernelBuildOptLevel::O3});
        auto cp = CreateKernel(p1, m_kpath("bh_muse/mm/compute_muse_lm_head.cpp"), crs,
            ComputeConfig{.math_fidelity = lw.is_bfp8 ? MathFidelity::HiFi2 : MathFidelity::LoFi, .compile_args = {two_stage ? 1u : 0u}, .opt_level = KernelBuildOptLevel::O3});

        CoreCoord c0_phys = dev->worker_core_from_logical_core(CoreCoord{0u, 0u});
        auto pack_rect_xy = [&](CoreCoord lc0, CoreCoord lc1) -> uint32_t {
            CoreCoord p0 = dev->worker_core_from_logical_core(lc0);
            CoreCoord p1p = dev->worker_core_from_logical_core(lc1);
            uint32_t x0 = static_cast<uint32_t>(std::min(p0.x, p1p.x));
            uint32_t y0 = static_cast<uint32_t>(std::min(p0.y, p1p.y));
            uint32_t x1 = static_cast<uint32_t>(std::max(p0.x, p1p.x));
            uint32_t y1 = static_cast<uint32_t>(std::max(p0.y, p1p.y));
            return (x0 & 0xFFu) | ((y0 & 0xFFu) << 8) | ((x1 & 0xFFu) << 16) | ((y1 & 0xFFu) << 24);
        };

        std::vector<uint32_t> r_common = {
            static_cast<uint32_t>(a->address()),
            static_cast<uint32_t>(lw.buf->address()),
            kt, sub_w, block_k, (rect_w & 0xFFFFu) | (rect_total << 16)
        };
        if (use_mcast) {
            uint32_t sem_pk = (sender_sem & 0xFFu) | ((recv_sem & 0xFFu) << 8) | ((valid_sem & 0xFFu) << 16);
            uint32_t sender_pk = (static_cast<uint32_t>(c0_phys.x) & 0xFFu) |
                                 ((static_cast<uint32_t>(c0_phys.y) & 0xFFu) << 8) |
                                 ((rect_total - 1u) << 16);
            uint32_t r0_nd = (rect_w > 1u) ? (rect_w - 1u) : 0u;
            uint32_t r1_nd = (rect_h > 1u) ? (rect_w * (rect_h - 1u)) : 0u;
            uint32_t r0_xy = (r0_nd > 0u) ? pack_rect_xy(CoreCoord{1u, 0u}, CoreCoord{rect_w - 1u, 0u}) : 0u;
            uint32_t r1_xy = (r1_nd > 0u) ? pack_rect_xy(CoreCoord{0u, 1u}, CoreCoord{rect_w - 1u, rect_h - 1u}) : 0u;
            r_common.insert(r_common.end(), {sem_pk, sender_pk, r0_xy, r1_xy, (r0_nd & 0xFFFFu) | (r1_nd << 16)});
        }
        if (two_stage) {
            r_common.push_back(static_cast<uint32_t>(lm_head_lo.buf->address()));
            r_common.push_back(lm_kt_hi);
        }
        r_common.insert(r_common.end(), slot_pk.begin(), slot_pk.end());
        if (two_stage) {
            uint32_t n_pw = (kt + 3u) >> 2;
            for (uint32_t i = 0u; i < n_pw; ++i) {
                uint32_t pw = 0u;
                for (uint32_t j = 0u; j < 4u; ++j) {
                    uint32_t idx = (i << 2) + j;
                    if (idx < kt) pw |= (static_cast<uint32_t>(lm_tile_perm[idx]) << (j << 3));
                }
                r_common.push_back(pw);
            }
        }
        SetCommonRuntimeArgs(p1, rd, r_common);

        uint32_t c0_sem_pk = (static_cast<uint32_t>(c0_phys.x) & 0xFFu) |
                             ((static_cast<uint32_t>(c0_phys.y) & 0xFFu) << 8) |
                             ((sem_done & 0xFFu) << 16);
        std::vector<uint32_t> w_common = {
            static_cast<uint32_t>(lw.buf->address()),
            kt, sub_w, block_k, rect_w, rect_total, n_active,
            m_rows, eff_vocab, static_cast<uint32_t>(lm_out_buf->address()),
            c0_sem_pk,
            (lw.b_start_n[0] & 0xFFFFu) | (lw.b_start_n[1] << 16),
            (lw.b_start_n[2] & 0xFFFFu) | (lw.b_start_n[3] << 16),
            (lw.b_start_n[4] & 0xFFFFu) | (lw.b_start_n[5] << 16),
            (lw.b_start_n[6] & 0xFFFFu) | (lw.b_start_n[7] << 16)
        };
        if (two_stage) {
            w_common.push_back(static_cast<uint32_t>(lm_head_lo.buf->address()));
            w_common.push_back(lm_kt_hi);
        }
        w_common.insert(w_common.end(), slot_pk.begin(), slot_pk.end());
        SetCommonRuntimeArgs(p1, wr, w_common);

        std::vector<uint32_t> c_common = {kt, sub_w, block_k, rect_w};
        if (two_stage) {
            c_common.push_back(lm_kt_hi);
        }
        std::vector<uint32_t> nt_pk((rect_total + 1u) / 2u, 0u);
        for (uint32_t i = 0u; i < rect_total; ++i) {
            uint32_t nt_i = (slot_pk[i] >> 3) & 0xFFFu;
            nt_pk[i >> 1] |= (nt_i << ((i & 1u) << 4));
        }
        c_common.insert(c_common.end(), nt_pk.begin(), nt_pk.end());
        SetCommonRuntimeArgs(p1, cp, c_common);

        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(p1));
        return wl;
    }

    bool use_lm_rescore() const {
        return lm_head_2stage && !lm_host_bf16.empty() && m_env_flag("RAD_TT_MUSE_LM_RESCORE", true);
    }

    MusePipelinePack build_decode_pack(int seq_id, uint32_t b_rows, bool is_multi) {
        MusePipelinePack pack;
        uint32_t tall = (b_rows <= 8u) ? 8u : ((b_rows <= 16u) ? 16u : 32u);
        uint32_t lm_tall = tall;
        uint32_t q_nt = static_cast<uint32_t>((n_head * head_dim) / 32);
        uint32_t kv_nt = static_cast<uint32_t>((n_head_kv * head_dim) / 32);
        const bool rescore = use_lm_rescore();

        pack.workloads.push_back(wl_fused_norm(embd_in_1t_buf, 0u, nullptr, layers[0].attn_norm.buf, 1u, 0u));

        const uint32_t multi_splits = (is_multi && b_rows >= 4u && (grid_size.x * grid_size.y) >= 96u) ? 3u : 0u;
        for (int li = 0; li < n_layers; ++li) {
            const auto& l = layers[li];
            pack.workloads.push_back(wl_mm_dec(l.qkvg, y_buf, q_buf, gate_buf, k_buf, v_buf, 1u, tall, q_nt, q_nt * 2u, q_nt * 2u + kv_nt));
            pack.workloads.push_back(wl_muse_attn(seq_id, li, 1u, is_multi, 0u, multi_splits));
            pack.workloads.push_back(wl_mm_dec(l.o, attn_out_buf, delta_buf, nullptr, nullptr, nullptr, 0u, tall));
            pack.workloads.push_back(wl_fused_norm(embd_in_1t_buf, 1u, l.post_attn_norm.buf, l.ffn_norm.buf, 1u, 0u));
            pack.workloads.push_back(wl_mm_dec(l.ffn_gu, y_buf, ffn_act_buf, nullptr, nullptr, nullptr, 2u, tall));
            pack.workloads.push_back(wl_mm_dec(l.ffn_down, ffn_act_buf, delta_buf, nullptr, nullptr, nullptr, 0u, tall));

            const bool is_final = (li + 1 == n_layers);
            const auto& next_w = !is_final ? layers[li + 1].attn_norm.buf : out_norm.buf;
            const auto& next_y = (is_final && rescore) ? lm_in_1t_buf : y_buf;
            auto tit = layer_to_tap.find(li);
            const bool write_tap = (has_dstreamer && tit != layer_to_tap.end() && static_cast<size_t>(tit->second) < tap_bufs.size() && tap_bufs[tit->second]);
            uint32_t norm_mode = write_tap ? 2u : 1u;
            pack.workloads.push_back(wl_fused_norm(embd_in_1t_buf, norm_mode, l.post_ffn_norm.buf, next_w, 1u, 0u, write_tap ? tap_bufs[tit->second] : nullptr, next_y));
        }
        uint32_t m_rows_arg = std::min<uint32_t>(b_rows, lm_tall);
        pack.workloads.push_back(wl_lm_head8(lm_head, rescore ? lm_in_1t_buf : y_buf, m_rows_arg, static_cast<uint32_t>(vocab_size), !rescore, lm_tall));
        return pack;
    }

    distributed::MeshWorkload wl_muse_add(
        const std::shared_ptr<distributed::MeshBuffer>& a,
        const std::shared_ptr<distributed::MeshBuffer>& b,
        const std::shared_ptr<distributed::MeshBuffer>& out,
        uint32_t a_off,
        uint32_t b_off,
        uint32_t o_off,
        uint32_t total_tiles
    ) {
        Program prog = CreateProgram(*dev);
        auto [nc, all_cores, g1, g2, w1, w2] = split_work_to_cores(grid_size, total_tiles);
        (void)nc;
        m_add_cb(prog, all_cores, tt::CBIndex::c_0, 2u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, all_cores, tt::CBIndex::c_1, 2u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, all_cores, tt::CBIndex::c_16, 2u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        std::vector<uint32_t> rct;
        TensorAccessorArgs(*a).append_to(rct);
        TensorAccessorArgs(*b).append_to(rct);
        std::vector<uint32_t> wct;
        TensorAccessorArgs(*out).append_to(wct);
        auto rd = CreateKernel(prog, m_kpath("bh_muse/ds/reader_muse_add.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct, .opt_level = KernelBuildOptLevel::O3});
        auto wr = CreateKernel(prog, m_kpath("bh_muse/ds/writer_muse_add.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct, .opt_level = KernelBuildOptLevel::O3});
        auto cp = CreateKernel(prog, m_kpath("bh_muse/ds/compute_muse_add.cpp"), all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {}, .opt_level = KernelBuildOptLevel::O3});
        uint32_t off = 0u;
        for (const auto& [ranges, wpc] : {std::make_pair(g1, w1), std::make_pair(g2, w2)}) {
            if (!wpc) continue;
            for (const auto& r : ranges.ranges()) {
                for (const auto& c : r) {
                    SetRuntimeArgs(prog, rd, c, {
                        static_cast<uint32_t>(a->address()),
                        static_cast<uint32_t>(b->address()),
                        a_off + off, b_off + off, wpc
                    });
                    SetRuntimeArgs(prog, wr, c, {static_cast<uint32_t>(out->address()), o_off + off, wpc});
                    SetRuntimeArgs(prog, cp, c, {wpc});
                    off += wpc;
                }
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_ds_conv(
        const std::shared_ptr<distributed::MeshBuffer>& hid,
        const std::shared_ptr<distributed::MeshBuffer>& dyn,
        const std::shared_ptr<distributed::MeshBuffer>& base,
        const std::shared_ptr<distributed::MeshBuffer>& x,
        const std::shared_ptr<distributed::MeshBuffer>& out,
        uint32_t block_size,
        uint32_t group_size,
        uint32_t side,
        uint32_t add_mode,
        uint32_t n_tiles,
        uint32_t b_total
    ) {
        Program prog = CreateProgram(*dev);
        auto [nc, all_cores, g1, g2, w1, w2] = split_work_to_cores(grid_size, n_tiles);
        (void)nc;
        m_add_cb(prog, all_cores, tt::CBIndex::c_0, 2u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, all_cores, tt::CBIndex::c_1, 2u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, all_cores, tt::CBIndex::c_2, 2u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, all_cores, tt::CBIndex::c_3, 2u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, all_cores, tt::CBIndex::c_4, 2u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, all_cores, tt::CBIndex::c_5, 2u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, all_cores, tt::CBIndex::c_6, 2u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, all_cores, tt::CBIndex::c_7, 2u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, all_cores, tt::CBIndex::c_8, MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, all_cores, tt::CBIndex::c_16, 2u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, all_cores, tt::CBIndex::c_24, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, all_cores, tt::CBIndex::c_25, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, all_cores, tt::CBIndex::c_26, MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, all_cores, tt::CBIndex::c_27, MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        std::vector<uint32_t> rct = {0u, add_mode, n_tiles};
        TensorAccessorArgs(*hid).append_to(rct);
        TensorAccessorArgs(*dyn).append_to(rct);
        TensorAccessorArgs(*base).append_to(rct);
        TensorAccessorArgs(*x).append_to(rct);
        std::vector<uint32_t> wct = {0u, add_mode, n_tiles};
        TensorAccessorArgs(*out).append_to(wct);
        auto rd = CreateKernel(prog, m_kpath("bh_muse/ds/reader_muse_ds_conv.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct, .opt_level = KernelBuildOptLevel::O3});
        auto wr = CreateKernel(prog, m_kpath("bh_qwen4/ops/writer_ds_ops.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct, .opt_level = KernelBuildOptLevel::O3});
        auto cp = CreateKernel(prog, m_kpath("bh_qwen4/ops/compute_ds_ops.cpp"), all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .compile_args = {0u, add_mode}, .opt_level = KernelBuildOptLevel::O3});
        uint32_t off = 0u;
        for (const auto& [ranges, wpc] : {std::make_pair(g1, w1), std::make_pair(g2, w2)}) {
            if (!wpc) continue;
            for (const auto& r : ranges.ranges()) {
                for (const auto& c : r) {
                    SetRuntimeArgs(prog, rd, c, {
                        static_cast<uint32_t>(hid->address()),
                        static_cast<uint32_t>(dyn->address()),
                        static_cast<uint32_t>(base->address()),
                        static_cast<uint32_t>(x->address()),
                        block_size, group_size, side, off, wpc, b_total
                    });
                    SetRuntimeArgs(prog, wr, c, {static_cast<uint32_t>(out->address()), off, wpc});
                    SetRuntimeArgs(prog, cp, c, {wpc});
                    off += wpc;
                }
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_muse_ds_attn(
        int seq_id,
        int dl,
        uint32_t mode,
        uint32_t mt,
        const std::shared_ptr<distributed::MeshBuffer>& q_src,
        const std::shared_ptr<distributed::MeshBuffer>& k_src,
        const std::shared_ptr<distributed::MeshBuffer>& v_src,
        const std::shared_ptr<distributed::MeshBuffer>& out_dst
    ) {
        const auto& d = ds_layers[dl];
        const auto& sq = seqs[seq_id];
        const uint32_t nh = static_cast<uint32_t>(ds_n_head > 0 ? ds_n_head : n_head);
        const uint32_t nkh = static_cast<uint32_t>(ds_n_head_kv > 0 ? ds_n_head_kv : n_head_kv);
        const uint32_t total_jobs = (mode == 0u) ? (mt * nkh) : nh;
        const uint32_t max_cores = grid_size.x * grid_size.y;
        const uint32_t n_workers = std::min<uint32_t>(total_jobs, max_cores);
        const uint32_t rect_w = std::min<uint32_t>(grid_size.x, n_workers);
        const uint32_t rect_h = (n_workers + rect_w - 1u) / rect_w;
        CoreRangeSet crs(CoreRange(CoreCoord{0u, 0u}, CoreCoord{rect_w - 1u, rect_h - 1u}));
        Program prog = CreateProgram(*dev);

        m_add_cb(prog, crs, tt::CBIndex::c_0, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_1, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_2, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_4, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_5, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_6, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_8, 8u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_9, 8u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_10, 2u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_11, MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_12, 2u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_13, 2u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_16, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_20, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_21, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_23, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_24, 2u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_25, MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_26, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_27, 4u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, crs, tt::CBIndex::c_28, sizeof(MuseCtrlHeader), MUSE_CTRL_PAGE_BYTES, tt::DataFormat::UInt32);
        if (mode == 2u) {
            m_add_cb(prog, crs, tt::CBIndex::c_29, MUSE_KV_PAGE_TABLE_BYTES, MUSE_KV_PAGE_TABLE_BYTES, tt::DataFormat::UInt32);
        }
        m_add_cb(prog, crs, tt::CBIndex::c_31, 8u * MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);

        const auto& kr_ref = (mode == 2u && multi_ds_pt_buf) ? multi_ds_pt_buf : sq.ds_k_ring[dl];
        const auto& vr_ref = (mode == 2u && multi_ds_pt_buf) ? multi_ds_pt_buf : sq.ds_v_ring[dl];
        std::vector<uint32_t> rct = {mode};
        TensorAccessorArgs(*ctrl_buf).append_to(rct);
        TensorAccessorArgs(*q_src).append_to(rct);
        TensorAccessorArgs(*k_src).append_to(rct);
        TensorAccessorArgs(*v_src).append_to(rct);
        TensorAccessorArgs(*d.q_norm.buf).append_to(rct);
        TensorAccessorArgs(*d.k_norm.buf).append_to(rct);
        TensorAccessorArgs(*cos_sin_rope_buf).append_to(rct);
        TensorAccessorArgs(*kr_ref).append_to(rct);
        TensorAccessorArgs(*vr_ref).append_to(rct);

        std::vector<uint32_t> wct = {mode};
        TensorAccessorArgs(*out_dst).append_to(wct);

        auto rd = CreateKernel(prog, m_kpath("bh_muse/ds/reader_muse_ds_attn.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct, .opt_level = KernelBuildOptLevel::O3});
        auto wr = CreateKernel(prog, m_kpath("bh_muse/ds/writer_muse_ds_attn.cpp"), crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct, .opt_level = KernelBuildOptLevel::O3});
        auto cp = CreateKernel(prog, m_kpath("bh_muse/ds/compute_muse_ds_attn.cpp"), crs,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi2, .fp32_dest_acc_en = true, .compile_args = {mode}, .opt_level = KernelBuildOptLevel::O3});

        SetCommonRuntimeArgs(prog, rd, {
            static_cast<uint32_t>(ctrl_buf->address()),
            static_cast<uint32_t>(q_src->address()),
            static_cast<uint32_t>(k_src->address()),
            static_cast<uint32_t>(v_src->address()),
            static_cast<uint32_t>(d.q_norm.buf->address()),
            static_cast<uint32_t>(d.k_norm.buf->address()),
            static_cast<uint32_t>(cos_sin_rope_buf->address()),
            static_cast<uint32_t>(kr_ref->address()),
            (mode == 2u) ? static_cast<uint32_t>(dl) : static_cast<uint32_t>(vr_ref->address()),
            nh, nkh, M_DS_RING_TILES, ds_causal_block, mt,
            static_cast<uint32_t>(sync_l1_buf->address()),
            rect_w, n_workers
        });
        SetCommonRuntimeArgs(prog, cp, {
            m_f32_bits(rms_eps), total_jobs,
            static_cast<uint32_t>(sync_l1_buf->address()),
            rect_w, n_workers
        });
        SetCommonRuntimeArgs(prog, wr, {
            static_cast<uint32_t>(out_dst->address()),
            nh, nkh, mt, rect_w, n_workers
        });

        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    distributed::MeshWorkload wl_muse_ds_scatter(
        int seq_id,
        int dl,
        bool is_v,
        uint32_t scatter_mode,
        const std::shared_ptr<distributed::MeshBuffer>& src_buf
    ) {
        const auto& sq = seqs[seq_id];
        const auto& dst_buf = (scatter_mode == 2u && multi_ds_pt_buf)
            ? multi_ds_pt_buf
            : (is_v ? sq.ds_v_ring[dl] : sq.ds_k_ring[dl]);
        const uint32_t kv_nt = static_cast<uint32_t>(ds_n_head_kv > 0 ? ds_n_head_kv : n_head_kv) * 4u;
        Program prog = CreateProgram(*dev);
        auto [nc, all_cores, g1, g2, w1, w2] = split_work_to_cores(grid_size, kv_nt);
        (void)nc;
        m_add_cb(prog, all_cores, tt::CBIndex::c_0, sizeof(MuseCtrlHeader), MUSE_CTRL_PAGE_BYTES, tt::DataFormat::UInt32);
        m_add_cb(prog, all_cores, tt::CBIndex::c_1, MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, all_cores, tt::CBIndex::c_2, MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        if (scatter_mode == 2u) {
            m_add_cb(prog, all_cores, tt::CBIndex::c_3, MUSE_KV_PAGE_TABLE_BYTES, MUSE_KV_PAGE_TABLE_BYTES, tt::DataFormat::UInt32);
        }
        std::vector<uint32_t> ct = {scatter_mode};
        TensorAccessorArgs(*ctrl_buf).append_to(ct);
        TensorAccessorArgs(*src_buf).append_to(ct);
        TensorAccessorArgs(*dst_buf).append_to(ct);
        auto k = CreateKernel(prog, m_kpath("bh_muse/ds/muse_ds_scatter_kv.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = ct, .opt_level = KernelBuildOptLevel::O3});
        uint32_t off = 0u;
        for (const auto& [ranges, wpc] : {std::make_pair(g1, w1), std::make_pair(g2, w2)}) {
            if (!wpc) continue;
            for (const auto& r : ranges.ranges()) {
                for (const auto& c : r) {
                    std::vector<uint32_t> rt = {
                        static_cast<uint32_t>(ctrl_buf->address()),
                        static_cast<uint32_t>(src_buf->address()),
                        static_cast<uint32_t>(dst_buf->address()),
                        kv_nt, M_DS_RING_TILES, off, wpc
                    };
                    if (scatter_mode == 2u) {
                        rt.push_back(static_cast<uint32_t>(dl));
                        rt.push_back(is_v ? 1u : 0u);
                    }
                    SetRuntimeArgs(prog, k, c, rt);
                    off += wpc;
                }
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    MusePipelinePack build_ds_sync_pack(int seq_id, uint32_t mt, bool use_path, uint32_t dec_tall) {
        MusePipelinePack pack;
        const uint32_t et = embd_tiles();
        const uint32_t kv_nt = static_cast<uint32_t>(ds_n_head_kv > 0 ? ds_n_head_kv : n_head_kv) * 4u;
        const size_t n_parts = std::min(ds_fc_parts.size(), tap_bufs.size());
        if (n_parts == 0u || !ds_hid_norm.loaded) {
            return pack;
        }
        for (size_t p = 0u; p < n_parts; ++p) {
            const auto& dst_p = (p == 0u) ? ds_ctx_a_buf : ds_ctx_b_buf;
            if (mt <= 1u) {
                pack.workloads.push_back(wl_mm_dec(ds_fc_parts[p], tap_bufs[p], dst_p, nullptr, nullptr, nullptr, 0u, dec_tall));
            } else {
                pack.workloads.push_back(wl_mm_pf(ds_fc_parts[p], tap_bufs[p], dst_p, nullptr, nullptr, nullptr, mt, 0u, et));
            }
            if (p > 0u) {
                pack.workloads.push_back(wl_muse_add(ds_ctx_a_buf, ds_ctx_b_buf, ds_ctx_a_buf, 0u, 0u, 0u, mt * et));
            }
        }
        pack.workloads.push_back(wl_fused_norm(ds_ctx_a_buf, 0u, nullptr, ds_hid_norm.buf, mt, 0u, nullptr, ds_ctx_b_buf));
        for (int dl = 0; dl < ds_n_layers && dl < static_cast<int>(ds_layers.size()); ++dl) {
            const auto& d = ds_layers[dl];
            if (!d.kv.loaded) continue;
            if (mt <= 1u) {
                pack.workloads.push_back(wl_mm_dec(d.kv, ds_ctx_b_buf, ds_k_buf, ds_v_buf, ds_v_buf, ds_v_buf, 1u, dec_tall, kv_nt, kv_nt * 2u, kv_nt * 2u));
            } else {
                pack.workloads.push_back(wl_mm_pf(d.kv, ds_ctx_b_buf, ds_k_buf, ds_v_buf, ds_v_buf, ds_v_buf, mt, 1u, kv_nt, kv_nt, kv_nt * 2u, kv_nt * 2u, kv_nt, kv_nt, kv_nt));
            }
            pack.workloads.push_back(wl_muse_ds_attn(seq_id, dl, 0u, mt, ds_q_buf, ds_k_buf, ds_v_buf, ds_k_rot_buf));
            pack.workloads.push_back(wl_muse_ds_scatter(seq_id, dl, false, use_path ? 1u : 0u, ds_k_rot_buf));
            pack.workloads.push_back(wl_muse_ds_scatter(seq_id, dl, true, use_path ? 1u : 0u, ds_v_buf));
        }
        return pack;
    }

    MusePipelinePack build_ds_sync_multi_pack(uint32_t dec_tall) {
        MusePipelinePack pack;
        const uint32_t et = embd_tiles();
        const uint32_t kv_nt = static_cast<uint32_t>(ds_n_head_kv > 0 ? ds_n_head_kv : n_head_kv) * 4u;
        const size_t n_parts = std::min(ds_fc_parts.size(), tap_bufs.size());
        if (n_parts == 0u || !ds_hid_norm.loaded || !multi_ds_pt_buf) {
            return pack;
        }
        for (size_t p = 0u; p < n_parts; ++p) {
            const auto& dst_p = (p == 0u) ? ds_ctx_a_buf : ds_ctx_b_buf;
            pack.workloads.push_back(wl_mm_dec(ds_fc_parts[p], tap_bufs[p], dst_p, nullptr, nullptr, nullptr, 0u, dec_tall));
            if (p > 0u) {
                pack.workloads.push_back(wl_muse_add(ds_ctx_a_buf, ds_ctx_b_buf, ds_ctx_a_buf, 0u, 0u, 0u, et));
            }
        }
        pack.workloads.push_back(wl_fused_norm(ds_ctx_a_buf, 0u, nullptr, ds_hid_norm.buf, 1u, 0u, nullptr, ds_ctx_b_buf));
        for (int dl = 0; dl < ds_n_layers && dl < static_cast<int>(ds_layers.size()); ++dl) {
            const auto& d = ds_layers[dl];
            if (!d.kv.loaded) continue;
            pack.workloads.push_back(wl_mm_dec(d.kv, ds_ctx_b_buf, ds_k_buf, ds_v_buf, ds_v_buf, ds_v_buf, 1u, dec_tall, kv_nt, kv_nt * 2u, kv_nt * 2u));
            pack.workloads.push_back(wl_muse_ds_attn(0, dl, 0u, 1u, ds_q_buf, ds_k_buf, ds_v_buf, ds_k_rot_buf));
            pack.workloads.push_back(wl_muse_ds_scatter(0, dl, false, 2u, ds_k_rot_buf));
            pack.workloads.push_back(wl_muse_ds_scatter(0, dl, true, 2u, ds_v_buf));
        }
        return pack;
    }

    void sync_ds_context_multi(uint32_t dec_tall) {
        if (!has_dstreamer || ds_n_layers <= 0 || ds_fc_parts.empty() || tap_bufs.empty() || !ds_hid_norm.loaded || !multi_ds_pt_buf) {
            return;
        }
        uint64_t key = static_cast<uint64_t>(dec_tall);
        auto it = ds_sync_multi_cache.find(key);
        if (it == ds_sync_multi_cache.end()) {
            it = ds_sync_multi_cache.emplace(key, build_ds_sync_multi_pack(dec_tall)).first;
        }
        execute_pack(it->second, true);
    }

    void sync_ds_context(int seq_id, int pos0, int n_tok, bool use_path, uint32_t mt, uint32_t tall_hint = 0u) {
        if (!has_dstreamer || ds_n_layers <= 0 || ds_fc_parts.empty() || tap_bufs.empty() || !ds_hid_norm.loaded) {
            return;
        }
        if (seq_id < 0 || seq_id >= static_cast<int>(MUSE_MAX_SEQS) || n_tok <= 0) {
            return;
        }
        ensure_seq_ds_rings(seq_id);
        uint32_t dec_tall = (mt > 1u) ? 32u : ((tall_hint > 0u) ? tall_hint : ((n_tok <= 8) ? 8u : ((n_tok <= 16) ? 16u : 32u)));
        uint64_t key = (static_cast<uint64_t>(seq_id) << 32) | (static_cast<uint64_t>(mt) << 12) |
                       (static_cast<uint64_t>(dec_tall) << 1) | (use_path ? 1ULL : 0ULL);
        auto it = ds_sync_cache.find(key);
        if (it == ds_sync_cache.end()) {
            it = ds_sync_cache.emplace(key, build_ds_sync_pack(seq_id, mt, use_path, dec_tall)).first;
        }
        bool allow_tr = (mt <= 1u) || (mt == (M_PREFILL_CHUNK / 32u));
        execute_pack(it->second, allow_tr);
        seqs[seq_id].ds_kv_synced_pos = pos0 + n_tok;
    }

    distributed::MeshWorkload wl_extract_rows(
        const std::shared_ptr<distributed::MeshBuffer>& src_buf,
        const std::shared_ptr<distributed::MeshBuffer>& dst_buf,
        uint32_t src_tm,
        uint32_t src_r0,
        uint32_t n_rows
    ) {
        uint32_t et = embd_tiles();
        Program prog = CreateProgram(*dev);
        auto [nc, all_cores, g1, g2, w1, w2] = split_work_to_cores(grid_size, et);
        (void)nc;
        m_add_cb(prog, all_cores, tt::CBIndex::c_0, MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, all_cores, tt::CBIndex::c_1, MUSE_TILE_BF16, MUSE_TILE_BF16, tt::DataFormat::Float16_b);
        m_add_cb(prog, all_cores, tt::CBIndex::c_2, MUSE_CTRL_PAGE_BYTES, MUSE_CTRL_PAGE_BYTES, tt::DataFormat::UInt32);
        std::vector<uint32_t> ct;
        TensorAccessorArgs(*src_buf).append_to(ct);
        TensorAccessorArgs(*dst_buf).append_to(ct);
        TensorAccessorArgs(*ctrl_buf).append_to(ct);
        auto k = CreateKernel(prog, m_kpath("bh_muse/ops/muse_extract_row.cpp"), all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = ct, .opt_level = KernelBuildOptLevel::O3});
        uint32_t off = 0u;
        for (const auto& [ranges, wpc] : {std::make_pair(g1, w1), std::make_pair(g2, w2)}) {
            if (!wpc) continue;
            for (const auto& r : ranges.ranges()) {
                for (const auto& c : r) {
                    SetRuntimeArgs(prog, k, c, {
                        static_cast<uint32_t>(src_buf->address()),
                        static_cast<uint32_t>(dst_buf->address()),
                        static_cast<uint32_t>(ctrl_buf->address()),
                        et, src_tm, src_r0, n_rows, off, wpc
                    });
                    off += wpc;
                }
            }
        }
        distributed::MeshWorkload wl;
        wl.add_program(dev_range, std::move(prog));
        return wl;
    }

    MusePipelinePack build_prefill_pack(int seq_id, uint32_t mt, bool run_lm_head, bool aligned_kv) {
        MusePipelinePack pack;
        uint32_t et = embd_tiles();
        uint32_t ft = ff_tiles();
        uint32_t q_nt = static_cast<uint32_t>((n_head * head_dim) / 32);
        uint32_t kv_nt = static_cast<uint32_t>((n_head_kv * head_dim) / 32);
        const bool use_pf_split = (aligned_kv && mt >= 3u && (grid_size.x * grid_size.y) >= 96u);
        const uint32_t pf_splits = use_pf_split ? 3u : 0u;
        const bool use_dev_embd = (mt >= 2u && tok_embd_lo_buf && tok_embd_hi_buf);
        const bool use_attn_bfp8 = (use_pf_split && mt >= 8u && attn_out_pf_buf && m_env_flag("RAD_TT_MUSE_ATTN_BFP8", true));
        const bool rescore = use_lm_rescore();

        const auto& x_use = (mt <= 1u) ? embd_in_1t_buf : x_buf;
        if (use_dev_embd) {
            pack.workloads.push_back(wl_embed_muse(x_use, mt));
        }
        const bool pf_bfp8 = (mt >= 2u && y_pf_buf && ffn_act_pf_buf);
        const auto& y_pf_use = pf_bfp8 ? y_pf_buf : y_buf;
        const auto& act_pf_use = pf_bfp8 ? ffn_act_pf_buf : ffn_act_buf;
        pack.workloads.push_back(wl_fused_norm(x_use, 0u, nullptr, layers[0].attn_norm.buf, mt, 0u, nullptr, y_pf_use, pf_bfp8));

        for (int li = 0; li < n_layers; ++li) {
            const auto& l = layers[li];
            pack.workloads.push_back(wl_mm_pf(l.qkvg, y_pf_use, q_buf, gate_buf, k_buf, v_buf, mt, 1u, q_nt, q_nt, q_nt * 2u, q_nt * 2u + kv_nt, q_nt, kv_nt, kv_nt, pf_bfp8, false));
            if (use_pf_split) {
                pack.workloads.push_back(wl_muse_kv_prep(seq_id, li, mt));
            }
            if (use_pf_split && mt >= 8u) {
                pack.workloads.push_back(wl_muse_attn_pf(seq_id, li, mt, use_attn_bfp8));
            } else {
                pack.workloads.push_back(wl_muse_attn(seq_id, li, mt, false, pf_splits));
            }
            const auto& o_in = use_attn_bfp8 ? attn_out_pf_buf : attn_out_buf;
            pack.workloads.push_back(wl_mm_pf(l.o, o_in, delta_buf, nullptr, nullptr, nullptr, mt, 0u, et, 0u, 0u, 0u, 0u, 0u, 0u, use_attn_bfp8, false));
            pack.workloads.push_back(wl_fused_norm(x_use, 1u, l.post_attn_norm.buf, l.ffn_norm.buf, mt, 0u, nullptr, y_pf_use, pf_bfp8));
            pack.workloads.push_back(wl_mm_pf(l.ffn_gu, y_pf_use, act_pf_use, nullptr, nullptr, nullptr, mt, 2u, ft, 0u, 0u, 0u, 0u, 0u, 0u, pf_bfp8, pf_bfp8));
            pack.workloads.push_back(wl_mm_pf(l.ffn_down, act_pf_use, delta_buf, nullptr, nullptr, nullptr, mt, 0u, et, 0u, 0u, 0u, 0u, 0u, 0u, pf_bfp8, false));

            const bool is_final_out = (li + 1 == n_layers);
            const bool next_y_bfp8 = pf_bfp8 && !(is_final_out && run_lm_head);
            const auto& next_y_dst = next_y_bfp8 ? y_pf_buf : y_buf;
            const auto& next_w = !is_final_out ? layers[li + 1].attn_norm.buf : out_norm.buf;
            auto tit = layer_to_tap.find(li);
            const bool write_tap = (has_dstreamer && tit != layer_to_tap.end() && static_cast<size_t>(tit->second) < tap_bufs.size() && tap_bufs[tit->second]);
            uint32_t norm_mode = write_tap ? 2u : 1u;
            const uint32_t tail_tm = (is_final_out && run_lm_head && !write_tap && mt > 1u) ? (mt - 1u) : 0xFFFFFFFFu;
            pack.workloads.push_back(wl_fused_norm(x_use, norm_mode, l.post_ffn_norm.buf, next_w, mt, 0u, write_tap ? tap_bufs[tit->second] : nullptr, next_y_dst, next_y_bfp8, tail_tm));
        }
        if (run_lm_head) {
            pack.workloads.push_back(wl_extract_rows(y_buf, lm_in_1t_buf, 0xFFFFFFFFu, 0u, 1u));
            pack.workloads.push_back(wl_lm_head8(lm_head, lm_in_1t_buf, 1u, static_cast<uint32_t>(vocab_size), !rescore, 8u));
        }
        return pack;
    }

    MusePipelinePack build_ds_draft_multi_pack(uint32_t uniform_k, uint32_t tall) {
        MusePipelinePack pack;
        const uint32_t b_total = tall;
        const uint32_t et = embd_tiles();
        const uint32_t q_nt = static_cast<uint32_t>(ds_n_head > 0 ? ds_n_head : n_head) * 4u;
        const uint32_t kv_nt = static_cast<uint32_t>(ds_n_head_kv > 0 ? ds_n_head_kv : n_head_kv) * 4u;
        const uint32_t gs = static_cast<uint32_t>(ds_group_size > 0 ? ds_group_size : 32);

        auto x_cur = ds_x_buf;
        auto x_alt = ds_x_next_buf;
        for (int dl = 0; dl < ds_n_layers && dl < static_cast<int>(ds_layers.size()); ++dl) {
            const auto& d = ds_layers[dl];
            pack.workloads.push_back(wl_fused_norm(x_cur, 0u, nullptr, d.in_norm.buf, 1u, 0u, nullptr, ds_y_buf));

            const bool has_ac = d.conv_proj.loaded && d.base_kern.loaded && ds_dyn_buf && ds_conv_buf;
            if (has_ac) {
                pack.workloads.push_back(wl_mm_dec(d.conv_proj, ds_y_buf, ds_dyn_buf, nullptr, nullptr, nullptr, 0u, tall));
                pack.workloads.push_back(wl_ds_conv(ds_y_buf, ds_dyn_buf, d.base_kern.buf, x_cur, ds_conv_buf, uniform_k, gs, 0u, 0u, et, b_total));
            }
            const auto& attn_in = has_ac ? ds_conv_buf : ds_y_buf;
            pack.workloads.push_back(wl_mm_dec(d.qkv, attn_in, ds_q_buf, ds_k_buf, ds_v_buf, ds_v_buf, 1u, tall, q_nt, q_nt + kv_nt, q_nt + kv_nt * 2u));
            pack.workloads.push_back(wl_muse_ds_attn(0, dl, 2u, 1u, ds_q_buf, ds_k_buf, ds_v_buf, ds_attn_buf));
            pack.workloads.push_back(wl_mm_dec(d.o, ds_attn_buf, ds_delta_buf, nullptr, nullptr, nullptr, 0u, tall));
            if (has_ac) {
                pack.workloads.push_back(wl_ds_conv(ds_delta_buf, ds_dyn_buf, d.base_kern.buf, x_cur, x_alt, uniform_k, gs, 1u, 1u, et, b_total));
            } else {
                pack.workloads.push_back(wl_muse_add(x_cur, ds_delta_buf, x_alt, 0u, 0u, 0u, et));
            }
            std::swap(x_cur, x_alt);

            pack.workloads.push_back(wl_fused_norm(x_cur, 0u, nullptr, d.post_norm.buf, 1u, 0u, nullptr, ds_y_buf));
            const bool has_fc = d.ffn_conv_proj.loaded && d.ffn_base_kern.loaded && ds_dyn_buf && ds_conv_buf;
            if (has_fc) {
                pack.workloads.push_back(wl_mm_dec(d.ffn_conv_proj, ds_y_buf, ds_dyn_buf, nullptr, nullptr, nullptr, 0u, tall));
                pack.workloads.push_back(wl_ds_conv(ds_y_buf, ds_dyn_buf, d.ffn_base_kern.buf, x_cur, ds_conv_buf, uniform_k, gs, 0u, 0u, et, b_total));
            }
            const auto& ffn_in = has_fc ? ds_conv_buf : ds_y_buf;
            pack.workloads.push_back(wl_mm_dec(d.ffn_gu, ffn_in, ds_act_buf, nullptr, nullptr, nullptr, 2u, tall));
            pack.workloads.push_back(wl_mm_dec(d.down, ds_act_buf, ds_delta_buf, nullptr, nullptr, nullptr, 0u, tall));
            if (has_fc) {
                pack.workloads.push_back(wl_ds_conv(ds_delta_buf, ds_dyn_buf, d.ffn_base_kern.buf, x_cur, x_alt, uniform_k, gs, 1u, 1u, et, b_total));
            } else {
                pack.workloads.push_back(wl_muse_add(x_cur, ds_delta_buf, x_alt, 0u, 0u, 0u, et));
            }
            std::swap(x_cur, x_alt);
        }

        const auto& out_w = ds_out_norm.loaded ? ds_out_norm.buf : out_norm.buf;
        pack.workloads.push_back(wl_fused_norm(x_cur, 0u, nullptr, out_w, 1u, 0u, nullptr, ds_y_buf));
        const bool use_shortlist = ds_lm_head.loaded && !ds_lm_id_map.empty();
        const auto& head_w = use_shortlist ? ds_lm_head : lm_head;
        const uint32_t eff_vocab = use_shortlist ? static_cast<uint32_t>(ds_lm_id_map.size()) : static_cast<uint32_t>(vocab_size);
        pack.workloads.push_back(wl_lm_head8(head_w, ds_y_buf, tall, eff_vocab, true, tall));
        return pack;
    }

    MusePipelinePack build_ds_draft_pack(int seq_id, uint32_t k_len, bool top1_only) {
        MusePipelinePack pack;
        const uint32_t tall = (k_len <= 8u) ? 8u : 16u;
        const uint32_t et = embd_tiles();
        const uint32_t q_nt = static_cast<uint32_t>(ds_n_head > 0 ? ds_n_head : n_head) * 4u;
        const uint32_t kv_nt = static_cast<uint32_t>(ds_n_head_kv > 0 ? ds_n_head_kv : n_head_kv) * 4u;
        const uint32_t gs = static_cast<uint32_t>(ds_group_size > 0 ? ds_group_size : 32);

        auto x_cur = ds_x_buf;
        auto x_alt = ds_x_next_buf;
        for (int dl = 0; dl < ds_n_layers && dl < static_cast<int>(ds_layers.size()); ++dl) {
            const auto& d = ds_layers[dl];
            pack.workloads.push_back(wl_fused_norm(x_cur, 0u, nullptr, d.in_norm.buf, 1u, 0u, nullptr, ds_y_buf));

            const bool has_ac = d.conv_proj.loaded && d.base_kern.loaded && ds_dyn_buf && ds_conv_buf;
            if (has_ac) {
                pack.workloads.push_back(wl_mm_dec(d.conv_proj, ds_y_buf, ds_dyn_buf, nullptr, nullptr, nullptr, 0u, tall));
                pack.workloads.push_back(wl_ds_conv(ds_y_buf, ds_dyn_buf, d.base_kern.buf, x_cur, ds_conv_buf, k_len, gs, 0u, 0u, et, k_len));
            }
            const auto& attn_in = has_ac ? ds_conv_buf : ds_y_buf;
            pack.workloads.push_back(wl_mm_dec(d.qkv, attn_in, ds_q_buf, ds_k_buf, ds_v_buf, ds_v_buf, 1u, tall, q_nt, q_nt + kv_nt, q_nt + kv_nt * 2u));
            pack.workloads.push_back(wl_muse_ds_attn(seq_id, dl, 1u, 1u, ds_q_buf, ds_k_buf, ds_v_buf, ds_attn_buf));
            pack.workloads.push_back(wl_mm_dec(d.o, ds_attn_buf, ds_delta_buf, nullptr, nullptr, nullptr, 0u, tall));
            if (has_ac) {
                pack.workloads.push_back(wl_ds_conv(ds_delta_buf, ds_dyn_buf, d.base_kern.buf, x_cur, x_alt, k_len, gs, 1u, 1u, et, k_len));
            } else {
                pack.workloads.push_back(wl_muse_add(x_cur, ds_delta_buf, x_alt, 0u, 0u, 0u, et));
            }
            std::swap(x_cur, x_alt);

            pack.workloads.push_back(wl_fused_norm(x_cur, 0u, nullptr, d.post_norm.buf, 1u, 0u, nullptr, ds_y_buf));
            const bool has_fc = d.ffn_conv_proj.loaded && d.ffn_base_kern.loaded && ds_dyn_buf && ds_conv_buf;
            if (has_fc) {
                pack.workloads.push_back(wl_mm_dec(d.ffn_conv_proj, ds_y_buf, ds_dyn_buf, nullptr, nullptr, nullptr, 0u, tall));
                pack.workloads.push_back(wl_ds_conv(ds_y_buf, ds_dyn_buf, d.ffn_base_kern.buf, x_cur, ds_conv_buf, k_len, gs, 0u, 0u, et, k_len));
            }
            const auto& ffn_in = has_fc ? ds_conv_buf : ds_y_buf;
            pack.workloads.push_back(wl_mm_dec(d.ffn_gu, ffn_in, ds_act_buf, nullptr, nullptr, nullptr, 2u, tall));
            pack.workloads.push_back(wl_mm_dec(d.down, ds_act_buf, ds_delta_buf, nullptr, nullptr, nullptr, 0u, tall));
            if (has_fc) {
                pack.workloads.push_back(wl_ds_conv(ds_delta_buf, ds_dyn_buf, d.ffn_base_kern.buf, x_cur, x_alt, k_len, gs, 1u, 1u, et, k_len));
            } else {
                pack.workloads.push_back(wl_muse_add(x_cur, ds_delta_buf, x_alt, 0u, 0u, 0u, et));
            }
            std::swap(x_cur, x_alt);
        }

        const auto& out_w = ds_out_norm.loaded ? ds_out_norm.buf : out_norm.buf;
        pack.workloads.push_back(wl_fused_norm(x_cur, 0u, nullptr, out_w, 1u, 0u, nullptr, ds_y_buf));
        if (!top1_only && ds_sel_proj.loaded && ds_h_proj_buf) {
            pack.workloads.push_back(wl_mm_dec(ds_sel_proj, ds_y_buf, ds_h_proj_buf, nullptr, nullptr, nullptr, 0u, tall));
        }
        const bool use_shortlist = ds_lm_head.loaded && !ds_lm_id_map.empty();
        const auto& head_w = use_shortlist ? ds_lm_head : lm_head;
        const uint32_t eff_vocab = use_shortlist ? static_cast<uint32_t>(ds_lm_id_map.size()) : static_cast<uint32_t>(vocab_size);
        const uint32_t r_end = std::min<uint32_t>(k_len, tall);
        const uint32_t m_rows_arg = (r_end > 1u) ? ((1u << 16) | r_end) : 1u;
        pack.workloads.push_back(wl_lm_head8(head_w, ds_y_buf, m_rows_arg, eff_vocab, top1_only, tall));
        return pack;
    }

    MusePipelinePack build_commit_pack(int seq_id) {
        MusePipelinePack pack;
        const auto& sq = seqs[seq_id];
        const auto& kvpt_ref = sq.kv_page_table_buf ? *sq.kv_page_table_buf : *ctrl_buf;
        for (int li = 0; li < n_layers; ++li) {
            const auto& l = layers[li];
            uint32_t is_swa = l.is_swa ? 1u : 0u;
            uint32_t kvm = (is_swa == 0u) ? kv_mode_u32() : 0u;
            uint32_t kv_tb = (kvm == 4u) ? MUSE_TILE_BFP4 : MUSE_TILE_BF16;
            tt::DataFormat kv_df = (kvm == 4u) ? tt::DataFormat::Bfp4_b : tt::DataFormat::Float16_b;
            Program prog = CreateProgram(*dev);
            CoreRangeSet crs(CoreRange(CoreCoord{0u, 0u}, CoreCoord{1u, 0u}));
            m_add_cb(prog, crs, tt::CBIndex::c_0, sizeof(MuseCtrlHeader), MUSE_CTRL_PAGE_BYTES, tt::DataFormat::UInt32);
            m_add_cb(prog, crs, tt::CBIndex::c_1, MUSE_KV_PAGE_TABLE_BYTES, MUSE_KV_PAGE_TABLE_BYTES, tt::DataFormat::UInt32);
            m_add_cb(prog, crs, tt::CBIndex::c_2, 4u * kv_tb, kv_tb, kv_df);
            m_add_cb(prog, crs, tt::CBIndex::c_3, 4u * kv_tb, kv_tb, kv_df);

            std::vector<uint32_t> ct = {is_swa, kvm};
            TensorAccessorArgs(*ctrl_buf).append_to(ct);
            TensorAccessorArgs(*tree_k_buf).append_to(ct);
            TensorAccessorArgs(*tree_v_buf).append_to(ct);
            TensorAccessorArgs(kvpt_ref).append_to(ct);

            auto k = CreateKernel(prog, m_kpath("bh_muse/ops/muse_commit_kv.cpp"), crs,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = ct});
            uint32_t swa_k_addr = (is_swa && l.swa_idx >= 0) ? static_cast<uint32_t>(sq.swa_k_rings[l.swa_idx]->address()) : 0u;
            uint32_t swa_v_addr = (is_swa && l.swa_idx >= 0) ? static_cast<uint32_t>(sq.swa_v_rings[l.swa_idx]->address()) : 0u;
            for (uint32_t kh = 0u; kh < 2u; ++kh) {
                SetRuntimeArgs(prog, k, CoreCoord{kh, 0u}, {
                    static_cast<uint32_t>(ctrl_buf->address()),
                    static_cast<uint32_t>(tree_k_buf->address()),
                    static_cast<uint32_t>(tree_v_buf->address()),
                    static_cast<uint32_t>(kvpt_ref.address()),
                    swa_k_addr,
                    swa_v_addr,
                    static_cast<uint32_t>(li),
                    static_cast<uint32_t>(std::max(0, l.glob_idx)),
                    kh
                });
            }
            distributed::MeshWorkload wl;
            wl.add_program(dev_range, std::move(prog));
            pack.workloads.push_back(std::move(wl));
        }
        return pack;
    }

    void execute_pack(MusePipelinePack& pack, bool allow_trace) {
        auto& cq = dev->mesh_command_queue(0);
        pack.last_use = ++trace_clock;
        if (allow_trace && pack.has_trace) {
            dev->replay_mesh_trace(cq, pack.trace_id, false);
            return;
        }
        const bool trace_wl = []() {
            const char* e = std::getenv("RAD_TT_MUSE_TRACE_WL");
            return e && e[0] == '1';
        }();
        if (!pack.binaries_warmed) {
            release_traces_for_alloc();
            for (size_t wi = 0u; wi < pack.workloads.size(); ++wi) {
                if (trace_wl) {
                    std::fprintf(stderr, "rad-tt-muse[WL] warm %zu/%zu\n", wi, pack.workloads.size());
                    std::fflush(stderr);
                }
                distributed::EnqueueMeshWorkload(cq, pack.workloads[wi], false);
                if (trace_wl) {
                    distributed::Finish(cq);
                }
            }
            distributed::Finish(cq);
            pack.binaries_warmed = true;
            return;
        }
        for (size_t wi = 0u; wi < pack.workloads.size(); ++wi) {
            if (trace_wl) {
                std::fprintf(stderr, "rad-tt-muse[WL] run %zu/%zu\n", wi, pack.workloads.size());
                std::fflush(stderr);
            }
            distributed::EnqueueMeshWorkload(cq, pack.workloads[wi], false);
            if (trace_wl) {
                distributed::Finish(cq);
            }
        }
        if (allow_trace && !pack.trace_failed) {
            try {
                distributed::Finish(cq);
                evict_global_traces_if_full();
                auto tid = dev->begin_mesh_trace(cq);
                for (auto& wl : pack.workloads) {
                    distributed::EnqueueMeshWorkload(cq, wl, false);
                }
                dev->end_mesh_trace(cq, tid);
                pack.trace_id = tid;
                pack.has_trace = true;
                std::fprintf(stderr, "rad-tt-muse: captured trace (n_wl=%zu active=%zu)\n", pack.workloads.size(), count_active_traces());
                std::fflush(stderr);
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "rad-tt-muse: trace capture failed (n_wl=%zu): %s\n", pack.workloads.size(), ex.what());
                std::fflush(stderr);
                pack.trace_failed = true;
            }
        }
    }

    void write_ctrl(const MuseCtrlHeader& hdr) {
        auto& cq = dev->mesh_command_queue(0);
        auto& words = ctrl_stage_ring[(ctrl_stage_idx++) & 3u];
        if (words.size() < (sizeof(MuseCtrlHeader) + 3u) / 4u) {
            words.assign((sizeof(MuseCtrlHeader) + 3u) / 4u, 0u);
        }
        std::memcpy(words.data(), &hdr, sizeof(MuseCtrlHeader));
        distributed::EnqueueWriteMeshBuffer(cq, ctrl_buf, words, false);
    }

    void read_lm_out(MuseLmHeadOut& out, bool top1_only, bool apply_softcap = true) {
        auto& cq = dev->mesh_command_queue(0);
        if (lm_out_words.size() < (sizeof(MuseLmHeadOut) + 3u) / 4u) {
            lm_out_words.assign((sizeof(MuseLmHeadOut) + 3u) / 4u, 0u);
        }
        distributed::EnqueueReadMeshBuffer(cq, lm_out_words, lm_out_buf, true);
        std::memcpy(&out, lm_out_words.data(), sizeof(MuseLmHeadOut));
        if (!top1_only && apply_softcap) {
            for (int r = 0; r < 32; ++r) {
                for (int j = 0; j < 16; ++j) {
                    float v = m_bf16_to_f32(out.top16_vals_bf16[r][j]);
                    out.top16_vals_bf16[r][j] = m_f32_to_bf16(m_apply_softcap(v, output_multiplier, final_logit_softcap));
                }
            }
        }
    }

    void rescore_lm_out(MuseLmHeadOut& out, uint32_t n_rows) {
        if (!use_lm_rescore() || !lm_in_1t_buf || n_rows == 0u) return;
        auto& cq = dev->mesh_command_queue(0);
        const uint32_t et = embd_tiles();
        const size_t need_words = static_cast<size_t>(et) * (MUSE_TILE_BF16 / 4u);
        if (lm_y_read_words.size() < need_words) {
            lm_y_read_words.assign(need_words, 0u);
        }
        distributed::EnqueueReadMeshBuffer(cq, lm_y_read_words, lm_in_1t_buf, true);
        const uint16_t* u16 = reinterpret_cast<const uint16_t*>(lm_y_read_words.data());
        const uint32_t lim = std::min<uint32_t>(static_cast<uint32_t>(lm_host_in), et * 32u);
        const uint32_t rows = std::min<uint32_t>(n_rows, 32u);
        std::vector<float> y_row(lim);
        for (uint32_t r = 0u; r < rows; ++r) {
            const uint32_t face_lo = (r >> 4) << 1;
            const uint32_t fr = r & 15u;
            const uint32_t off0 = (face_lo << 8) + (fr << 4);
            const uint32_t off1 = ((face_lo + 1u) << 8) + (fr << 4);
            for (uint32_t td = 0u; td < et; ++td) {
                const uint32_t c0 = td << 5;
                if (c0 >= lim) break;
                const uint16_t* tile = u16 + static_cast<size_t>(td) * 1024u;
                const uint32_t rem = lim - c0;
                const uint32_t n0 = std::min<uint32_t>(rem, 16u);
                const uint32_t n1 = (rem > 16u) ? std::min<uint32_t>(rem - 16u, 16u) : 0u;
                for (uint32_t c = 0u; c < n0; ++c) y_row[c0 + c] = m_bf16_to_f32(tile[off0 + c]);
                for (uint32_t c = 0u; c < n1; ++c) y_row[c0 + 16u + c] = m_bf16_to_f32(tile[off1 + c]);
            }
            int32_t best_id = out.pred_toks[r];
            float best_val = -1e30f;
            for (int j = 0; j < 16; ++j) {
                int32_t cid = out.top16_ids[r][j];
                if (cid < 0 || cid >= lm_host_out) continue;
                const uint16_t* wrow = lm_host_bf16.data() + static_cast<size_t>(cid) * static_cast<size_t>(lm_host_in);
                float dot = 0.0f;
                for (uint32_t c = 0u; c < lim; ++c) {
                    dot += y_row[c] * m_bf16_to_f32(wrow[c]);
                }
                if (dot > best_val || (dot == best_val && cid < best_id)) {
                    best_val = dot;
                    best_id = cid;
                }
            }
            out.pred_toks[r] = best_id;
        }
    }

    std::vector<float> debug_read_row(std::shared_ptr<distributed::MeshBuffer> buf, uint32_t n_tiles, uint32_t n_elems, uint32_t row_idx) {
        auto& cq = dev->mesh_command_queue(0);
        std::vector<uint32_t> words(buf->size() / 4u, 0u);
        distributed::EnqueueReadMeshBuffer(cq, words, buf, true);
        const uint16_t* u16 = reinterpret_cast<const uint16_t*>(words.data());
        uint32_t lim = std::min<uint32_t>(n_elems, n_tiles * 32u);
        uint32_t tm = row_idx >> 5;
        uint32_t r = row_idx & 31u;
        std::vector<float> out(lim, 0.0f);
        for (uint32_t c = 0u; c < lim; ++c) {
            uint32_t t = tm * n_tiles + (c >> 5);
            uint32_t lc = c & 31u;
            uint32_t off = muse_tile_elem_off(r, lc);
            out[c] = m_bf16_to_f32(u16[t * 1024u + off]);
        }
        return out;
    }

    std::vector<float> debug_read_row0(std::shared_ptr<distributed::MeshBuffer> buf, uint32_t n_tiles, uint32_t n_elems) {
        return debug_read_row(buf, n_tiles, n_elems, 0u);
    }

    void debug_compare_vec(const char* tag, const std::vector<float>& tt, const std::vector<float>& cpu) {
        size_t n = std::min(tt.size(), cpu.size());
        double dot = 0.0, na = 0.0, nb = 0.0;
        float max_abs = 0.0f;
        for (size_t i = 0u; i < n; ++i) {
            float d = std::fabs(tt[i] - cpu[i]);
            if (d > max_abs) max_abs = d;
            dot += static_cast<double>(tt[i]) * static_cast<double>(cpu[i]);
            na += static_cast<double>(tt[i]) * static_cast<double>(tt[i]);
            nb += static_cast<double>(cpu[i]) * static_cast<double>(cpu[i]);
        }
        double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
        std::fprintf(stderr, "rad-tt-muse[PFDBG] %-18s cos=%.6f max_err=%.5f TT=[%.4f,%.4f,%.4f,%.4f] CPU=[%.4f,%.4f,%.4f,%.4f]\n",
            tag, cos_sim, max_abs,
            n > 0 ? tt[0] : 0.0f, n > 1 ? tt[1] : 0.0f, n > 2 ? tt[2] : 0.0f, n > 3 ? tt[3] : 0.0f,
            n > 0 ? cpu[0] : 0.0f, n > 1 ? cpu[1] : 0.0f, n > 2 ? cpu[2] : 0.0f, n > 3 ? cpu[3] : 0.0f);
        std::fflush(stderr);
    }

    void run_debug_pf_check(int seq_id, const int32_t* tok_ids, int n_dbg) {
        if (n_dbg < 6) return;
        n_dbg = 6;
        auto& cq = dev->mesh_command_queue(0);
        release_traces_for_alloc();
        std::fprintf(stderr, "rad-tt-muse[PFDBG] === 6-TOK DISTINCT PREFILL+DECODE CHECK seq=%d toks=[%d,%d,%d,%d,%d,%d] ===\n",
            seq_id, tok_ids[0], tok_ids[1], tok_ids[2], tok_ids[3], tok_ids[4], tok_ids[5]);
        MuseCtrlHeader hdr{};
        hdr.m_tokens = static_cast<uint32_t>(n_dbg);
        hdr.pos0 = 0u;
        hdr.kv_len = 0u;
        hdr.is_tree = 0u;
        hdr.ctrl_flags = 0u;
        for (int i = 0; i < n_dbg; ++i) {
            hdr.tok_ids[i] = tok_ids[i];
            hdr.pos_ids[i] = i;
        }
        write_ctrl(hdr);
        write_embd_tokens(tok_ids, n_dbg, 1u);

        uint32_t et = embd_tiles();
        uint32_t ft = ff_tiles();
        uint32_t q_nt = static_cast<uint32_t>((n_head * head_dim) / 32);
        uint32_t kv_nt = static_cast<uint32_t>((n_head_kv * head_dim) / 32);
        auto run_wl = [&](distributed::MeshWorkload wl) {
            distributed::EnqueueMeshWorkload(cq, wl, false);
            distributed::Finish(cq);
        };
        auto dot_f32 = [](const float* a, const float* b, size_t n) -> float {
            double s = 0.0;
            for (size_t i = 0u; i < n; ++i) s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
            return static_cast<float>(s);
        };
        auto cpu_attn_ntok = [&](
            const std::vector<std::vector<float>>& qs,
            const std::vector<std::vector<float>>& gs,
            const std::vector<std::vector<float>>& ks,
            const std::vector<std::vector<float>>& vs,
            const std::vector<float>& qn,
            const std::vector<float>& kn,
            bool use_rope,
            std::vector<std::vector<float>>& outs
        ) {
            int n_t = static_cast<int>(qs.size());
            int dh = head_dim;
            int half = dh / 2;
            float inv_sd = 1.0f / std::sqrt(static_cast<float>(dh));
            auto prep_head = [&](const float* src, const std::vector<float>& w, int pos, std::vector<float>& dst) {
                dst.resize(static_cast<size_t>(dh));
                double ss = 0.0;
                for (int d = 0; d < dh; ++d) ss += static_cast<double>(src[d]) * static_cast<double>(src[d]);
                float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(dh)) + rms_eps);
                for (int d = 0; d < dh; ++d) {
                    float ww = (d < static_cast<int>(w.size())) ? w[d] : 1.0f;
                    dst[d] = src[d] * inv * ww;
                }
                if (use_rope && pos != 0) {
                    for (int j = 0; j < half; ++j) {
                        double freq = std::pow(static_cast<double>(rope_theta), -2.0 * static_cast<double>(j) / static_cast<double>(dh));
                        double ang = static_cast<double>(pos) * freq;
                        float cs = static_cast<float>(std::cos(ang));
                        float sn = static_cast<float>(std::sin(ang));
                        float x0 = dst[j];
                        float x1 = dst[half + j];
                        dst[j] = x0 * cs - x1 * sn;
                        dst[half + j] = x1 * cs + x0 * sn;
                    }
                }
            };
            outs.assign(static_cast<size_t>(n_t), std::vector<float>(static_cast<size_t>(n_head * dh), 0.0f));
            std::vector<std::vector<float>> pk(static_cast<size_t>(n_t));
            std::vector<float> pq;
            std::vector<float> scores(static_cast<size_t>(n_t), 0.0f);
            for (int h = 0; h < n_head; ++h) {
                int kh = h / (n_head / n_head_kv);
                int qoff = h * dh;
                int koff = kh * dh;
                for (int t = 0; t < n_t; ++t) {
                    prep_head(ks[t].data() + koff, kn, t, pk[t]);
                }
                for (int r = 0; r < n_t; ++r) {
                    prep_head(qs[r].data() + qoff, qn, r, pq);
                    float mx = -1e30f;
                    for (int c = 0; c <= r; ++c) {
                        scores[c] = dot_f32(pq.data(), pk[c].data(), static_cast<size_t>(dh)) * inv_sd;
                        if (scores[c] > mx) mx = scores[c];
                    }
                    double sum_e = 0.0;
                    for (int c = 0; c <= r; ++c) {
                        scores[c] = std::exp(scores[c] - mx);
                        sum_e += static_cast<double>(scores[c]);
                    }
                    float inv_s = static_cast<float>(1.0 / sum_e);
                    for (int d = 0; d < dh; ++d) {
                        double acc = 0.0;
                        for (int c = 0; c <= r; ++c) {
                            acc += static_cast<double>(scores[c] * inv_s) * static_cast<double>(vs[c][koff + d]);
                        }
                        float sig = 1.0f / (1.0f + std::exp(-gs[r][qoff + d]));
                        outs[r][qoff + d] = static_cast<float>(acc) * sig;
                    }
                }
            }
        };

        run_wl(wl_fused_norm(embd_in_1t_buf, 0u, nullptr, layers[0].attn_norm.buf, 1u, 0u));
        std::vector<std::vector<float>> pn(static_cast<size_t>(n_dbg));
        for (int r = 0; r < n_dbg; ++r) {
            pn[r] = debug_read_row(y_buf, et, static_cast<uint32_t>(n_embd), static_cast<uint32_t>(r));
        }

        std::vector<std::vector<float>> saved_l0_k, saved_l0_v, saved_l3_k, saved_l3_v;
        for (int li = 0; li < std::min(n_layers, 4); ++li) {
            const auto& l = layers[li];
            run_wl(wl_mm_pf(l.qkvg, y_buf, q_buf, gate_buf, k_buf, v_buf, 1u, 1u, q_nt, q_nt, q_nt * 2u, q_nt * 2u + kv_nt, q_nt, kv_nt, kv_nt));
            std::vector<std::vector<float>> qs(n_dbg), gs(n_dbg), ks(n_dbg), vs(n_dbg), tt_a(n_dbg);
            for (int r = 0; r < n_dbg; ++r) {
                qs[r] = debug_read_row(q_buf, q_nt, static_cast<uint32_t>(n_head * head_dim), static_cast<uint32_t>(r));
                gs[r] = debug_read_row(gate_buf, q_nt, static_cast<uint32_t>(n_head * head_dim), static_cast<uint32_t>(r));
                ks[r] = debug_read_row(k_buf, kv_nt, static_cast<uint32_t>(n_head_kv * head_dim), static_cast<uint32_t>(r));
                vs[r] = debug_read_row(v_buf, kv_nt, static_cast<uint32_t>(n_head_kv * head_dim), static_cast<uint32_t>(r));
            }
            if (li == 0) {
                saved_l0_k = ks;
                saved_l0_v = vs;
                if (dbg_l0_q.size() >= 4u * pn[0].size()) {
                    size_t kl = pn[0].size();
                    for (int ri : {0, 4, 5}) {
                        std::vector<float> cqr(4), tqr(qs[ri].begin(), qs[ri].begin() + 4);
                        for (int j = 0; j < 4; ++j) cqr[j] = dot_f32(pn[ri].data(), dbg_l0_q.data() + static_cast<size_t>(j) * kl, kl);
                        char tag[32];
                        std::snprintf(tag, sizeof(tag), "L0_pf_q[r%d]", ri);
                        debug_compare_vec(tag, tqr, cqr);
                    }
                }
            }
            if (li == 3) {
                saved_l3_k = ks;
                saved_l3_v = vs;
            }
            run_wl(wl_muse_attn(seq_id, li, 1u, false, 0u));
            for (int r = 0; r < n_dbg; ++r) {
                tt_a[r] = debug_read_row(attn_out_buf, q_nt, static_cast<uint32_t>(n_head * head_dim), static_cast<uint32_t>(r));
            }
            std::vector<std::vector<float>> cpu_a;
            const auto& qnv = (li == 0) ? dbg_l0_qn : ((li == 3) ? dbg_l3_qn : l.q_norm.host_f32);
            const auto& knv = (li == 0) ? dbg_l0_kn : ((li == 3) ? dbg_l3_kn : l.k_norm.host_f32);
            cpu_attn_ntok(qs, gs, ks, vs, qnv, knv, l.is_swa && !l.no_rope, cpu_a);
            if (li == 0 && l.is_swa && l.swa_idx >= 0 && seqs[seq_id].swa_k_rings[l.swa_idx]) {
                int dh = head_dim;
                int half = dh / 2;
                for (int ri : {0, 1, 5}) {
                    auto tt_kr = debug_read_row(seqs[seq_id].swa_k_rings[l.swa_idx], kv_nt, static_cast<uint32_t>(n_head_kv * dh), static_cast<uint32_t>(ri));
                    std::vector<float> cpu_kr(static_cast<size_t>(n_head_kv * dh), 0.0f);
                    for (int kh = 0; kh < n_head_kv; ++kh) {
                        const float* src = ks[ri].data() + kh * dh;
                        float* dst = cpu_kr.data() + kh * dh;
                        double ss = 0.0;
                        for (int d = 0; d < dh; ++d) ss += static_cast<double>(src[d]) * static_cast<double>(src[d]);
                        float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(dh)) + rms_eps);
                        for (int d = 0; d < dh; ++d) {
                            float ww = (d < static_cast<int>(knv.size())) ? knv[d] : 1.0f;
                            dst[d] = src[d] * inv * ww;
                        }
                        if (ri != 0) {
                            for (int j = 0; j < half; ++j) {
                                double freq = std::pow(static_cast<double>(rope_theta), -2.0 * static_cast<double>(j) / static_cast<double>(dh));
                                double ang = static_cast<double>(ri) * freq;
                                float cs = static_cast<float>(std::cos(ang));
                                float sn = static_cast<float>(std::sin(ang));
                                float x0 = dst[j];
                                float x1 = dst[half + j];
                                dst[j] = x0 * cs - x1 * sn;
                                dst[half + j] = x1 * cs + x0 * sn;
                            }
                        }
                    }
                    char ktag[32];
                    std::snprintf(ktag, sizeof(ktag), "L0_k_rot[r%d]", ri);
                    debug_compare_vec(ktag, tt_kr, cpu_kr);
                }
            }
            if (li == 0 || li == 1 || li == 3) {
                for (int ri : {0, 1, 2, 4, 5}) {
                    char tag[32];
                    std::snprintf(tag, sizeof(tag), "L%d_attn[r%d]", li, ri);
                    debug_compare_vec(tag, tt_a[ri], cpu_a[ri]);
                }
            }
            run_wl(wl_mm_pf(l.o, attn_out_buf, delta_buf, nullptr, nullptr, nullptr, 1u, 0u, et));
            run_wl(wl_fused_norm(embd_in_1t_buf, 1u, l.post_attn_norm.buf, l.ffn_norm.buf, 1u, 0u));
            if (li == 0 && dbg_l0_gate.size() >= 4u * static_cast<size_t>(n_embd) && dbg_l0_up.size() >= 4u * static_cast<size_t>(n_embd)) {
                auto pffn5 = debug_read_row(y_buf, et, static_cast<uint32_t>(n_embd), 5u);
                run_wl(wl_mm_pf(l.ffn_gu, y_buf, ffn_act_buf, nullptr, nullptr, nullptr, 1u, 2u, ft));
                auto sw5 = debug_read_row(ffn_act_buf, ft, static_cast<uint32_t>(n_ff), 5u);
                size_t kl = pffn5.size();
                std::vector<float> cs5(4), ts5(sw5.begin(), sw5.begin() + 4);
                for (int j = 0; j < 4; ++j) {
                    float gv = dot_f32(pffn5.data(), dbg_l0_gate.data() + static_cast<size_t>(j) * kl, kl);
                    float uv = dot_f32(pffn5.data(), dbg_l0_up.data() + static_cast<size_t>(j) * kl, kl);
                    cs5[j] = (gv / (1.0f + std::exp(-gv))) * uv;
                }
                debug_compare_vec("L0_pf_swiglu[r5]", ts5, cs5);
                run_wl(wl_mm_pf(l.ffn_down, ffn_act_buf, delta_buf, nullptr, nullptr, nullptr, 1u, 0u, et));
                auto dn5 = debug_read_row(delta_buf, et, static_cast<uint32_t>(n_embd), 5u);
                if (dbg_l0_down.size() >= 4u * sw5.size()) {
                    size_t dl = sw5.size();
                    std::vector<float> cd5(4), td5(dn5.begin(), dn5.begin() + 4);
                    for (int j = 0; j < 4; ++j) cd5[j] = dot_f32(sw5.data(), dbg_l0_down.data() + static_cast<size_t>(j) * dl, dl);
                    debug_compare_vec("L0_pf_down[r5]", td5, cd5);
                }
            } else {
                run_wl(wl_mm_pf(l.ffn_gu, y_buf, ffn_act_buf, nullptr, nullptr, nullptr, 1u, 2u, ft));
                run_wl(wl_mm_pf(l.ffn_down, ffn_act_buf, delta_buf, nullptr, nullptr, nullptr, 1u, 0u, et));
            }
            const auto& nwl = (li + 1 < n_layers) ? layers[li + 1].attn_norm.buf : out_norm.buf;
            run_wl(wl_fused_norm(embd_in_1t_buf, 1u, l.post_ffn_norm.buf, nwl, 1u, 0u));
        }

        auto y_r5 = debug_read_row(y_buf, et, static_cast<uint32_t>(n_embd), 5u);
        run_wl(wl_extract_rows(y_buf, lm_in_1t_buf, 0xFFFFFFFFu, 0u, 1u));
        auto ex_r0 = debug_read_row(lm_in_1t_buf, et, static_cast<uint32_t>(n_embd), 0u);
        debug_compare_vec("extract_r5->r0", ex_r0, y_r5);

        int32_t dec_tok = tok_ids[2];
        MuseCtrlHeader dhdr{};
        dhdr.m_tokens = 1u;
        dhdr.pos0 = static_cast<uint32_t>(n_dbg);
        dhdr.kv_len = static_cast<uint32_t>(n_dbg);
        dhdr.is_tree = 0u;
        dhdr.ctrl_flags = 0u;
        dhdr.tok_ids[0] = dec_tok;
        dhdr.pos_ids[0] = n_dbg;
        write_ctrl(dhdr);
        write_embd_tokens(&dec_tok, 1, 1u);
        run_wl(wl_fused_norm(embd_in_1t_buf, 0u, nullptr, layers[0].attn_norm.buf, 1u, 0u));
        for (int li = 0; li < std::min(n_layers, 4); ++li) {
            const auto& l = layers[li];
            run_wl(wl_mm_dec(l.qkvg, y_buf, q_buf, gate_buf, k_buf, v_buf, 1u, 8u, q_nt, q_nt * 2u, q_nt * 2u + kv_nt));
            std::vector<float> dq, dg, dk, dv;
            if (li == 0 || li == 3) {
                dq = debug_read_row0(q_buf, q_nt, static_cast<uint32_t>(n_head * head_dim));
                dg = debug_read_row0(gate_buf, q_nt, static_cast<uint32_t>(n_head * head_dim));
                dk = debug_read_row0(k_buf, kv_nt, static_cast<uint32_t>(n_head_kv * head_dim));
                dv = debug_read_row0(v_buf, kv_nt, static_cast<uint32_t>(n_head_kv * head_dim));
            }
            run_wl(wl_muse_attn(seq_id, li, 1u, false, 0u));
            if (li == 0 || li == 3) {
                auto tt_da = debug_read_row0(attn_out_buf, q_nt, static_cast<uint32_t>(n_head * head_dim));
                auto ks7 = (li == 0) ? saved_l0_k : saved_l3_k;
                auto vs7 = (li == 0) ? saved_l0_v : saved_l3_v;
                ks7.push_back(dk);
                vs7.push_back(dv);
                std::vector<std::vector<float>> qs7(static_cast<size_t>(n_dbg + 1), dq);
                std::vector<std::vector<float>> gs7(static_cast<size_t>(n_dbg + 1), dg);
                std::vector<std::vector<float>> outs7;
                const auto& qnv = (li == 0) ? dbg_l0_qn : dbg_l3_qn;
                const auto& knv = (li == 0) ? dbg_l0_kn : dbg_l3_kn;
                cpu_attn_ntok(qs7, gs7, ks7, vs7, qnv, knv, l.is_swa && !l.no_rope, outs7);
                char tag[32];
                std::snprintf(tag, sizeof(tag), "DEC_L%d_attn[p6]", li);
                debug_compare_vec(tag, tt_da, outs7[n_dbg]);
            }
            if (li == 3) break;
            run_wl(wl_mm_dec(l.o, attn_out_buf, delta_buf, nullptr, nullptr, nullptr, 0u, 8u));
            run_wl(wl_fused_norm(embd_in_1t_buf, 1u, l.post_attn_norm.buf, l.ffn_norm.buf, 1u, 0u));
            run_wl(wl_mm_dec(l.ffn_gu, y_buf, ffn_act_buf, nullptr, nullptr, nullptr, 2u, 8u));
            run_wl(wl_mm_dec(l.ffn_down, ffn_act_buf, delta_buf, nullptr, nullptr, nullptr, 0u, 8u));
            const auto& nwl = (li + 1 < n_layers) ? layers[li + 1].attn_norm.buf : out_norm.buf;
            run_wl(wl_fused_norm(embd_in_1t_buf, 1u, l.post_ffn_norm.buf, nwl, 1u, 0u));
        }
    }

    void debug_print_row0(const char* tag, std::shared_ptr<distributed::MeshBuffer> buf, uint32_t n_tiles, uint32_t n_elems) {
        auto row = debug_read_row0(buf, n_tiles, n_elems);
        double sum_sq = 0.0;
        for (float v : row) sum_sq += static_cast<double>(v) * static_cast<double>(v);
        float f0 = row.size() > 0u ? row[0] : 0.0f;
        float f1 = row.size() > 1u ? row[1] : 0.0f;
        float f2 = row.size() > 2u ? row[2] : 0.0f;
        float f3 = row.size() > 3u ? row[3] : 0.0f;
        std::fprintf(stderr, "rad-tt-muse[DBG] %-20s L2=%.5f f4=[%.5f, %.5f, %.5f, %.5f]\n",
            tag, std::sqrt(sum_sq), f0, f1, f2, f3);
        std::fflush(stderr);
    }

    void run_debug_l0_decode(int seq_id, int32_t tok_id, int pos) {
        auto& cq = dev->mesh_command_queue(0);
        release_traces_for_alloc();
        std::fprintf(stderr, "rad-tt-muse[DBG] === L0 TRACE seq=%d tok=%d pos=%d ===\n", seq_id, tok_id, pos);
        debug_print_row0("embed", embd_in_1t_buf, embd_tiles(), static_cast<uint32_t>(n_embd));
        uint32_t q_nt = static_cast<uint32_t>((n_head * head_dim) / 32);
        uint32_t kv_nt = static_cast<uint32_t>((n_head_kv * head_dim) / 32);
        auto run_wl = [&](distributed::MeshWorkload wl) {
            distributed::EnqueueMeshWorkload(cq, wl, false);
            distributed::Finish(cq);
        };
        auto dot_f32 = [](const float* a, const float* b, size_t n) -> float {
            double s = 0.0;
            for (size_t i = 0u; i < n; ++i) s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
            return static_cast<float>(s);
        };
        run_wl(wl_fused_norm(embd_in_1t_buf, 0u, nullptr, layers[0].attn_norm.buf, 1u, 0u));
        debug_print_row0("L0_pre_attn_norm", y_buf, embd_tiles(), static_cast<uint32_t>(n_embd));
        run_wl(wl_mm_dec(layers[0].qkvg, y_buf, q_buf, gate_buf, k_buf, v_buf, 1u, 8u, q_nt, q_nt * 2u, q_nt * 2u + kv_nt));
        debug_print_row0("L0_q", q_buf, q_nt, static_cast<uint32_t>(n_head * head_dim));
        debug_print_row0("L0_gate", gate_buf, q_nt, static_cast<uint32_t>(n_head * head_dim));
        debug_print_row0("L0_k", k_buf, kv_nt, static_cast<uint32_t>(n_head_kv * head_dim));
        debug_print_row0("L0_v", v_buf, kv_nt, static_cast<uint32_t>(n_head_kv * head_dim));
        run_wl(wl_muse_attn(seq_id, 0, 1u, false));
        auto attn_row = debug_read_row0(attn_out_buf, q_nt, static_cast<uint32_t>(n_head * head_dim));
        debug_print_row0("L0_attn_out", attn_out_buf, q_nt, static_cast<uint32_t>(n_head * head_dim));
        run_wl(wl_mm_dec(layers[0].o, attn_out_buf, delta_buf, nullptr, nullptr, nullptr, 0u, 8u));
        debug_print_row0("L0_o_proj", delta_buf, embd_tiles(), static_cast<uint32_t>(n_embd));
        if (dbg_l0_o.size() >= 4u * attn_row.size() && !attn_row.empty()) {
            size_t klen = attn_row.size();
            std::fprintf(stderr, "rad-tt-muse[DBG] %-20s f4=[%.5f, %.5f, %.5f, %.5f]\n",
                "CPU_L0_o_proj",
                dot_f32(attn_row.data(), dbg_l0_o.data() + 0u * klen, klen),
                dot_f32(attn_row.data(), dbg_l0_o.data() + 1u * klen, klen),
                dot_f32(attn_row.data(), dbg_l0_o.data() + 2u * klen, klen),
                dot_f32(attn_row.data(), dbg_l0_o.data() + 3u * klen, klen));
            std::fflush(stderr);
        }
        run_wl(wl_fused_norm(embd_in_1t_buf, 1u, layers[0].post_attn_norm.buf, layers[0].ffn_norm.buf, 1u, 0u));
        debug_print_row0("L0_post_attn_res", embd_in_1t_buf, embd_tiles(), static_cast<uint32_t>(n_embd));
        auto pffn_row = debug_read_row0(y_buf, embd_tiles(), static_cast<uint32_t>(n_embd));
        debug_print_row0("L0_pre_ffn_norm", y_buf, embd_tiles(), static_cast<uint32_t>(n_embd));
        run_wl(wl_mm_dec(layers[0].ffn_gu, y_buf, ffn_act_buf, nullptr, nullptr, nullptr, 2u, 8u));
        auto swiglu_row = debug_read_row0(ffn_act_buf, ff_tiles(), static_cast<uint32_t>(n_ff));
        debug_print_row0("L0_ffn_swiglu", ffn_act_buf, ff_tiles(), static_cast<uint32_t>(n_ff));
        if (dbg_l0_gate.size() >= 4u * pffn_row.size() && dbg_l0_up.size() >= 4u * pffn_row.size() && !pffn_row.empty()) {
            size_t klen = pffn_row.size();
            float cf[4];
            for (int r = 0; r < 4; ++r) {
                float g = dot_f32(pffn_row.data(), dbg_l0_gate.data() + static_cast<size_t>(r) * klen, klen);
                float u = dot_f32(pffn_row.data(), dbg_l0_up.data() + static_cast<size_t>(r) * klen, klen);
                cf[r] = (g / (1.0f + std::exp(-g))) * u;
            }
            std::fprintf(stderr, "rad-tt-muse[DBG] %-20s f4=[%.5f, %.5f, %.5f, %.5f]\n",
                "CPU_L0_ffn_swiglu", cf[0], cf[1], cf[2], cf[3]);
            std::fflush(stderr);
        }
        run_wl(wl_mm_dec(layers[0].ffn_down, ffn_act_buf, delta_buf, nullptr, nullptr, nullptr, 0u, 8u));
        debug_print_row0("L0_ffn_down", delta_buf, embd_tiles(), static_cast<uint32_t>(n_embd));
        if (dbg_l0_down.size() >= 4u * swiglu_row.size() && !swiglu_row.empty()) {
            size_t klen = swiglu_row.size();
            std::fprintf(stderr, "rad-tt-muse[DBG] %-20s f4=[%.5f, %.5f, %.5f, %.5f]\n",
                "CPU_L0_ffn_down",
                dot_f32(swiglu_row.data(), dbg_l0_down.data() + 0u * klen, klen),
                dot_f32(swiglu_row.data(), dbg_l0_down.data() + 1u * klen, klen),
                dot_f32(swiglu_row.data(), dbg_l0_down.data() + 2u * klen, klen),
                dot_f32(swiglu_row.data(), dbg_l0_down.data() + 3u * klen, klen));
            std::fflush(stderr);
        }
        const auto& next_w0 = (n_layers > 1) ? layers[1].attn_norm.buf : out_norm.buf;
        run_wl(wl_fused_norm(embd_in_1t_buf, 1u, layers[0].post_ffn_norm.buf, next_w0, 1u, 0u));
        debug_print_row0("L0_post_ffn_res", embd_in_1t_buf, embd_tiles(), static_cast<uint32_t>(n_embd));
        for (int li = 1; li < n_layers; ++li) {
            const auto& l = layers[li];
            run_wl(wl_mm_dec(l.qkvg, y_buf, q_buf, gate_buf, k_buf, v_buf, 1u, 8u, q_nt, q_nt * 2u, q_nt * 2u + kv_nt));
            run_wl(wl_muse_attn(seq_id, li, 1u, false));
            run_wl(wl_mm_dec(l.o, attn_out_buf, delta_buf, nullptr, nullptr, nullptr, 0u, 8u));
            run_wl(wl_fused_norm(embd_in_1t_buf, 1u, l.post_attn_norm.buf, l.ffn_norm.buf, 1u, 0u));
            run_wl(wl_mm_dec(l.ffn_gu, y_buf, ffn_act_buf, nullptr, nullptr, nullptr, 2u, 8u));
            run_wl(wl_mm_dec(l.ffn_down, ffn_act_buf, delta_buf, nullptr, nullptr, nullptr, 0u, 8u));
            const auto& nw = (li + 1 < n_layers) ? layers[li + 1].attn_norm.buf : out_norm.buf;
            run_wl(wl_fused_norm(embd_in_1t_buf, 1u, l.post_ffn_norm.buf, nw, 1u, 0u));
            if (li == 1 || li == 3 || li == 10 || li == 25 || li == n_layers - 1) {
                char tag[32];
                std::snprintf(tag, sizeof(tag), "L%d_post_ffn_res", li);
                debug_print_row0(tag, embd_in_1t_buf, embd_tiles(), static_cast<uint32_t>(n_embd));
            }
        }
        auto fn_row = debug_read_row0(y_buf, embd_tiles(), static_cast<uint32_t>(n_embd));
        debug_print_row0("final_norm", y_buf, embd_tiles(), static_cast<uint32_t>(n_embd));
        run_wl(wl_lm_head8(lm_head, y_buf, 1u, static_cast<uint32_t>(vocab_size), false, 8u));
        std::vector<uint32_t> raw_w((sizeof(MuseLmHeadOut) + 3u) / 4u, 0u);
        distributed::EnqueueReadMeshBuffer(cq, raw_w, lm_out_buf, true);
        MuseLmHeadOut lm_raw{};
        std::memcpy(&lm_raw, raw_w.data(), sizeof(MuseLmHeadOut));
        std::fprintf(stderr, "rad-tt-muse[DBG] top5_raw:");
        for (int j = 0; j < 5; ++j) {
            std::fprintf(stderr, " (%d: %.4f)", lm_raw.top16_ids[0][j], m_bf16_to_f32(lm_raw.top16_vals_bf16[0][j]));
        }
        std::fprintf(stderr, "\n");
        if (!dbg_lm_head_bf16.empty() && dbg_lm_in == static_cast<int>(fn_row.size())) {
            int top0 = lm_raw.top16_ids[0][0];
            if (top0 >= 0 && top0 < dbg_lm_out) {
                double d0 = 0.0;
                const uint16_t* rowp = dbg_lm_head_bf16.data() + static_cast<size_t>(top0) * static_cast<size_t>(dbg_lm_in);
                for (int c = 0; c < dbg_lm_in; ++c) d0 += static_cast<double>(fn_row[c]) * static_cast<double>(m_bf16_to_f32(rowp[c]));
                std::fprintf(stderr, "rad-tt-muse[DBG] CPU_lm_dot(top0=%d)=%.4f vs TT_raw=%.4f\n",
                    top0, d0, m_bf16_to_f32(lm_raw.top16_vals_bf16[0][0]));
            }
            struct IdVal { int id; float val; };
            std::array<std::vector<IdVal>, 16> per_thr;
            std::array<std::thread, 16> thr;
            for (int t = 0; t < 16; ++t) {
                thr[t] = std::thread([&, t]() {
                    int r0 = (dbg_lm_out * t) / 16;
                    int r1 = (dbg_lm_out * (t + 1)) / 16;
                    std::vector<IdVal> best(5, IdVal{-1, -1e30f});
                    for (int r = r0; r < r1; ++r) {
                        const uint16_t* rp = dbg_lm_head_bf16.data() + static_cast<size_t>(r) * static_cast<size_t>(dbg_lm_in);
                        float acc = 0.0f;
                        for (int c = 0; c < dbg_lm_in; ++c) acc += fn_row[c] * m_bf16_to_f32(rp[c]);
                        if (acc > best[4].val) {
                            best[4] = IdVal{r, acc};
                            for (int k = 4; k > 0 && best[k].val > best[k - 1].val; --k) std::swap(best[k], best[k - 1]);
                        }
                    }
                    per_thr[t] = std::move(best);
                });
            }
            for (int t = 0; t < 16; ++t) thr[t].join();
            std::vector<IdVal> all;
            for (int t = 0; t < 16; ++t) all.insert(all.end(), per_thr[t].begin(), per_thr[t].end());
            std::sort(all.begin(), all.end(), [](const IdVal& a, const IdVal& b) { return a.val > b.val; });
            std::fprintf(stderr, "rad-tt-muse[DBG] CPU_top5_raw:");
            for (int j = 0; j < 5 && j < static_cast<int>(all.size()); ++j) {
                std::fprintf(stderr, " (%d: %.4f)", all[j].id, all[j].val);
            }
            std::fprintf(stderr, "\n");
        }
        MuseLmHeadOut lm_dbg{};
        read_lm_out(lm_dbg, false);
        std::fprintf(stderr, "rad-tt-muse[DBG] top5_cap:");
        for (int j = 0; j < 5; ++j) {
            std::fprintf(stderr, " (%d: %.4f)", lm_dbg.top16_ids[0][j], m_bf16_to_f32(lm_dbg.top16_vals_bf16[0][j]));
        }
        std::fprintf(stderr, "\n");
        std::fflush(stderr);
    }

    void execute_pack_prof(MusePipelinePack& pack, const char* label, uint32_t m_toks) {
        auto& cq = dev->mesh_command_queue(0);
        double t_norm = 0.0, t_qkvg = 0.0, t_attn = 0.0, t_o = 0.0, t_gu = 0.0, t_dn = 0.0, t_lm = 0.0;
        const size_t n_wl = pack.workloads.size();
        const size_t per_l = (n_wl >= static_cast<size_t>(n_layers) * 8u + 1u) ? 8u : 7u;
        for (size_t i = 0u; i < n_wl; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            distributed::EnqueueMeshWorkload(cq, pack.workloads[i], false);
            distributed::Finish(cq);
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (i == 0u) {
                t_norm += ms;
            } else if (i <= static_cast<size_t>(n_layers) * per_l) {
                size_t k = (i - 1u) % per_l;
                if (per_l == 8u) {
                    if (k == 0u) t_qkvg += ms;
                    else if (k == 1u || k == 2u) t_attn += ms;
                    else if (k == 3u) t_o += ms;
                    else if (k == 4u) t_norm += ms;
                    else if (k == 5u) t_gu += ms;
                    else if (k == 6u) t_dn += ms;
                    else t_norm += ms;
                } else {
                    if (k == 0u) t_qkvg += ms;
                    else if (k == 1u) t_attn += ms;
                    else if (k == 2u) t_o += ms;
                    else if (k == 3u) t_norm += ms;
                    else if (k == 4u) t_gu += ms;
                    else if (k == 5u) t_dn += ms;
                    else t_norm += ms;
                }
            } else {
                t_lm += ms;
            }
        }
        double tot = t_norm + t_qkvg + t_attn + t_o + t_gu + t_dn + t_lm;
        std::fprintf(stderr, "rad-tt-muse[PROF] %s m=%u total=%.2fms (qkvg=%.2f attn=%.2f o=%.2f gu=%.2f dn=%.2f norm=%.2f lm=%.2f)\n",
            label, m_toks, tot, t_qkvg, t_attn, t_o, t_gu, t_dn, t_norm, t_lm);
        std::fflush(stderr);
    }
};

static std::mutex g_muse_mtx;
static int64_t g_muse_next_handle = 1;
static std::unordered_map<int64_t, std::unique_ptr<MuseEngine>> g_muse_engines;

static MuseEngine* muse_find(int64_t handle) {
    std::lock_guard<std::mutex> lk(g_muse_mtx);
    auto it = g_muse_engines.find(handle);
    return (it == g_muse_engines.end()) ? nullptr : it->second.get();
}

}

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
) {
    if (n_layers <= 0 || n_embd <= 0 || n_ff <= 0 || vocab_size <= 0 || max_ctx <= 0) return -1;
    auto dev = rad_tt_shared_get_device(dev_id);
    if (!dev) return -1;
    auto eng = std::make_unique<MuseEngine>();
    eng->dev_id = dev_id;
    eng->n_layers = n_layers;
    eng->n_embd = n_embd;
    eng->n_ff = n_ff;
    eng->n_head = n_head;
    eng->n_head_kv = n_head_kv;
    eng->head_dim = head_dim;
    eng->vocab_size = vocab_size;
    eng->max_ctx = max_ctx;
    eng->swa_window = (swa_window > 0) ? swa_window : 2048;
    eng->rope_theta = (rope_theta > 0.0f) ? rope_theta : 500000.0f;
    eng->rms_eps = (rms_eps > 0.0f) ? rms_eps : 1e-5f;
    eng->post_norm_eps = (post_norm_eps > 0.0f) ? post_norm_eps : 1e-8f;
    eng->qk_scale_factor = (qk_scale_factor > 0.0f) ? qk_scale_factor : 3.87f;
    eng->output_multiplier = (output_multiplier > 0.0f) ? output_multiplier : 0.19611613513818404f;
    eng->final_logit_softcap = final_logit_softcap;
    eng->kv_tq_bits = (max_ctx > 32768) ? 4 : 0;
    eng->dev = dev;
    eng->dev_range = distributed::MeshCoordinateRange(dev->shape());
    eng->layers.resize(static_cast<size_t>(n_layers));
    int swa_c = 0;
    int glob_c = 0;
    for (int i = 0; i < n_layers; ++i) {
        bool is_s = layer_is_swa ? ((layer_is_swa[i] & 1u) != 0u) : ((i % 4) != 3);
        bool no_r = layer_no_rope ? ((layer_no_rope[i] & 1u) != 0u) : !is_s;
        bool ilv = layer_no_rope ? ((layer_no_rope[i] & 2u) != 0u) : false;
        eng->layers[i].is_swa = is_s;
        eng->layers[i].no_rope = no_r;
        eng->layers[i].interleaved_rope = ilv;
        if (is_s) {
            eng->layers[i].swa_idx = swa_c++;
            eng->layers[i].glob_idx = -1;
        } else {
            eng->layers[i].swa_idx = -1;
            eng->layers[i].glob_idx = glob_c++;
        }
    }
    eng->n_swa_layers = static_cast<uint32_t>(swa_c);
    eng->n_glob_layers = static_cast<uint32_t>(glob_c);
    eng->init_cores_and_sync();

    std::lock_guard<std::mutex> lk(g_muse_mtx);
    int64_t h = g_muse_next_handle++;
    g_muse_engines[h] = std::move(eng);
    return h;
}

int rad_tt_muse_destroy(int64_t handle) {
    std::unique_ptr<MuseEngine> eng;
    {
        std::lock_guard<std::mutex> lk(g_muse_mtx);
        auto it = g_muse_engines.find(handle);
        if (it == g_muse_engines.end()) return -1;
        eng = std::move(it->second);
        g_muse_engines.erase(it);
    }
    if (!eng) return -1;
    std::lock_guard<std::mutex> elk(eng->exec_mtx);
    if (eng->dev) {
        distributed::Finish(eng->dev->mesh_command_queue(0));
    }
    eng->release_all_traces();
    eng->decode_cache.clear();
    eng->prefill_cache.clear();
    eng->commit_cache.clear();
    eng->ds_draft_cache.clear();
    eng->ds_sync_cache.clear();
    eng->ds_draft_multi_cache.clear();
    eng->ds_sync_multi_cache.clear();
    return 0;
}

int rad_tt_muse_upload_tok_embd(int64_t handle, const uint16_t* bf16_rows, int vocab, int n_embd) {
    auto* eng = muse_find(handle);
    if (!eng || !bf16_rows || vocab <= 0 || n_embd != eng->n_embd) return -1;
    size_t n_elems = static_cast<size_t>(vocab) * static_cast<size_t>(n_embd);
    eng->tok_embd_host.resize(n_elems);
    eng->tok_embd_rms.assign(static_cast<size_t>(vocab), 1.0f);
    const float eps = eng->rms_eps;
    unsigned hw = std::thread::hardware_concurrency();
    unsigned n_thr = std::min<unsigned>(16u, std::max<unsigned>(1u, hw > 0u ? hw : 8u));
    auto worker = [&](unsigned tid) {
        int r0 = static_cast<int>((static_cast<uint64_t>(vocab) * tid) / n_thr);
        int r1 = static_cast<int>((static_cast<uint64_t>(vocab) * (tid + 1u)) / n_thr);
        for (int r = r0; r < r1; ++r) {
            const uint16_t* src = bf16_rows + static_cast<size_t>(r) * static_cast<size_t>(n_embd);
            uint16_t* dst = eng->tok_embd_host.data() + static_cast<size_t>(r) * static_cast<size_t>(n_embd);
            double ss = 0.0;
            for (int c = 0; c < n_embd; ++c) {
                float v = m_bf16_to_f32(src[c]);
                ss += static_cast<double>(v) * static_cast<double>(v);
            }
            float rms = std::sqrt(static_cast<float>(ss / static_cast<double>(n_embd)) + eps);
            float inv = 1.0f / rms;
            eng->tok_embd_rms[r] = rms;
            for (int c = 0; c < n_embd; ++c) {
                dst[c] = m_f32_to_bf16(m_bf16_to_f32(src[c]) * inv);
            }
        }
    };
    if (n_thr > 1u) {
        std::vector<std::thread> ts;
        ts.reserve(n_thr);
        for (unsigned t = 0u; t < n_thr; ++t) ts.emplace_back(worker, t);
        for (auto& t : ts) t.join();
    } else {
        worker(0u);
    }
    eng->tok_embd_vocab = vocab;
    if (m_env_flag("RAD_TT_MUSE_DEV_EMBD", false) && vocab >= 2) {
        const uint32_t et = eng->embd_tiles();
        const uint32_t row_bytes = et * 64u;
        const uint32_t pages_per_row = (row_bytes + MUSE_EMBD_PAGE_BYTES - 1u) / MUSE_EMBD_PAGE_BYTES;
        const uint32_t row_stride = pages_per_row * MUSE_EMBD_PAGE_BYTES;
        const uint32_t half_v = static_cast<uint32_t>((vocab + 1) / 2);
        const uint32_t hi_v = static_cast<uint32_t>(vocab) - half_v;
        const uint64_t lo_bytes = static_cast<uint64_t>(half_v) * row_stride;
        const uint64_t hi_bytes = static_cast<uint64_t>(hi_v) * row_stride;
        if (lo_bytes < (1ULL << 31) && hi_bytes < (1ULL << 31)) {
            eng->release_traces_for_alloc();
            eng->tok_embd_lo_buf = m_make_dram(eng->dev, lo_bytes, MUSE_EMBD_PAGE_BYTES);
            eng->tok_embd_hi_buf = m_make_dram(eng->dev, hi_bytes, MUSE_EMBD_PAGE_BYTES);
            eng->tok_embd_half_vocab = half_v;
            auto pack_half = [&](uint32_t v0, uint32_t cnt, std::shared_ptr<distributed::MeshBuffer>& dst_b) {
                std::vector<uint32_t> words(static_cast<size_t>((static_cast<uint64_t>(cnt) * row_stride + 3u) / 4u), 0u);
                uint8_t* raw = reinterpret_cast<uint8_t*>(words.data());
                const size_t src_row_b = static_cast<size_t>(n_embd) * sizeof(uint16_t);
                if (row_stride == src_row_b) {
                    std::memcpy(raw, eng->tok_embd_host.data() + static_cast<size_t>(v0) * static_cast<size_t>(n_embd), static_cast<size_t>(cnt) * src_row_b);
                } else {
                    for (uint32_t r = 0u; r < cnt; ++r) {
                        std::memcpy(raw + static_cast<size_t>(r) * row_stride, eng->tok_embd_host.data() + static_cast<size_t>(v0 + r) * static_cast<size_t>(n_embd), src_row_b);
                    }
                }
                auto& cq = eng->dev->mesh_command_queue(0);
                distributed::EnqueueWriteMeshBuffer(cq, dst_b, words, true);
            };
            rad_tt_shared_wake_and_touch(eng->dev_id);
            pack_half(0u, half_v, eng->tok_embd_lo_buf);
            pack_half(half_v, hi_v, eng->tok_embd_hi_buf);
            rad_tt_shared_add_dram_bytes(eng->tok_embd_lo_buf->size() + eng->tok_embd_hi_buf->size());
            std::fprintf(stderr, "rad-tt-muse: uploaded dual-buf tok_embd on device (%u + %u rows, %.2f GiB GDDR6, page=%u)\n",
                half_v, hi_v, static_cast<double>(lo_bytes + hi_bytes) / (1024.0 * 1024.0 * 1024.0), MUSE_EMBD_PAGE_BYTES);
            std::fflush(stderr);
            return 0;
        }
    }
    std::fprintf(stderr, "rad-tt-muse: staged tok_embd in host RAM (%d x %d, %.2f GiB, rms-normed + raw scale, 0 B GDDR6)\n",
        vocab, n_embd, static_cast<double>(n_elems * sizeof(uint16_t)) / (1024.0 * 1024.0 * 1024.0));
    std::fflush(stderr);
    return 0;
}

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
) {
    (void)in_l1;
    auto* eng = muse_find(handle);
    if (!eng || (!w_f32 && !w_bf16) || n_out <= 0 || n_in <= 0) return -1;
    bool is_bfp8 = (fmt_bfp8 != 0);

    auto copy_bf16 = [&](std::vector<uint16_t>& dst) {
        size_t cnt = static_cast<size_t>(n_out) * static_cast<size_t>(n_in);
        dst.resize(cnt);
        if (w_bf16) {
            std::memcpy(dst.data(), w_bf16, cnt * sizeof(uint16_t));
        } else {
            for (size_t i = 0u; i < cnt; ++i) dst[i] = m_f32_to_bf16(w_f32[i]);
        }
    };

    if (slot_id == MUSE_SLOT_LM_HEAD) {
        const char* dbg = std::getenv("RAD_TT_MUSE_DEBUG_L0");
        if (dbg && dbg[0] == '1') {
            copy_bf16(eng->dbg_lm_head_bf16);
            eng->dbg_lm_out = n_out;
            eng->dbg_lm_in = n_in;
        }
        const bool use_2stage = (!is_bfp8 && m_env_flag("RAD_TT_MUSE_LM_2STAGE", false) && ((n_in + 31) / 32) > 32);
        int rc = use_2stage
            ? eng->upload_lm_head_2stage(w_f32, w_bf16, n_out, n_in)
            : eng->upload_banked_dense(eng->lm_head, w_f32, w_bf16, n_out, n_in, is_bfp8, 4u);
        if (rc == 0) {
            if (use_2stage && eng->lm_head_2stage) {
                std::fprintf(stderr, "rad-tt-muse: uploaded 2-stage lm_head (%d x %d, %u BFP4 + %u BFP2 tiles, %.1f MB, rescore=%d)\n",
                    n_out, n_in, eng->lm_kt_hi, eng->lm_head_lo.kt,
                    static_cast<double>(eng->lm_head.total_bytes + eng->lm_head_lo.total_bytes) / (1024.0 * 1024.0),
                    eng->use_lm_rescore() ? 1 : 0);
            } else {
                std::fprintf(stderr, "rad-tt-muse: uploaded lm_head (%d x %d, %s)\n", n_out, n_in, is_bfp8 ? "bfp8" : "bfp4");
            }
            std::fflush(stderr);
        }
        return rc;
    }
    auto unpermute_rows_bf16 = [&](std::vector<uint16_t>& rows, int rows_n, int cols_n) {
        int dh = eng->head_dim;
        if (dh <= 0 || (dh & 1) != 0 || (rows_n % dh) != 0) return;
        int half = dh / 2;
        int nh = rows_n / dh;
        std::vector<uint16_t> tmp(rows.size());
        size_t stride = static_cast<size_t>(cols_n);
        for (int h = 0; h < nh; ++h) {
            int base = h * dh;
            for (int j = 0; j < half; ++j) {
                std::memcpy(tmp.data() + static_cast<size_t>(base + j) * stride,
                            rows.data() + static_cast<size_t>(base + 2 * j) * stride,
                            stride * sizeof(uint16_t));
                std::memcpy(tmp.data() + static_cast<size_t>(base + half + j) * stride,
                            rows.data() + static_cast<size_t>(base + 2 * j + 1) * stride,
                            stride * sizeof(uint16_t));
            }
        }
        rows.swap(tmp);
    };

    if (slot_id == MUSE_SLOT_DS_FC) {
        int n_e = eng->n_embd;
        if (n_e <= 0 || (n_in % n_e) != 0) {
            return eng->upload_banked_dense(eng->ds_fc, w_f32, w_bf16, n_out, n_in, is_bfp8, 4u);
        }
        int n_parts = n_in / n_e;
        eng->ds_fc_parts.clear();
        eng->ds_fc_parts.resize(static_cast<size_t>(n_parts));
        std::vector<uint16_t> part_bf16(static_cast<size_t>(n_out) * static_cast<size_t>(n_e));
        for (int p = 0; p < n_parts; ++p) {
            for (int r = 0; r < n_out; ++r) {
                size_t dst_off = static_cast<size_t>(r) * static_cast<size_t>(n_e);
                size_t src_off = static_cast<size_t>(r) * static_cast<size_t>(n_in) + static_cast<size_t>(p) * static_cast<size_t>(n_e);
                if (w_bf16) {
                    std::memcpy(part_bf16.data() + dst_off, w_bf16 + src_off, static_cast<size_t>(n_e) * sizeof(uint16_t));
                } else {
                    for (int c = 0; c < n_e; ++c) {
                        part_bf16[dst_off + c] = m_f32_to_bf16(w_f32[src_off + c]);
                    }
                }
            }
            int rc = eng->upload_banked_dense(eng->ds_fc_parts[p], nullptr, part_bf16.data(), n_out, n_e, is_bfp8, 4u);
            if (rc != 0) return rc;
        }
        return 0;
    }
    if (slot_id == MUSE_SLOT_DS_SEL_PROJ) {
        return eng->upload_banked_dense(eng->ds_sel_proj, w_f32, w_bf16, n_out, n_in, is_bfp8, 2u);
    }
    if (slot_id >= MUSE_SLOT_DS_Q && slot_id <= MUSE_SLOT_DS_FFN_CONV_PROJ) {
        if (layer_idx < 0) return -1;
        if (layer_idx >= static_cast<int>(eng->ds_layers.size())) {
            eng->ds_layers.resize(static_cast<size_t>(layer_idx + 1));
        }
        auto& d = eng->ds_layers[layer_idx];
        switch (slot_id) {
            case MUSE_SLOT_DS_Q:
                copy_bf16(d.stage_q_bf16);
                d.stage_q_out = n_out;
                d.stage_in = n_in;
                if (eng->head_dim > 0) eng->ds_n_head = n_out / eng->head_dim;
                return 0;
            case MUSE_SLOT_DS_K:
                copy_bf16(d.stage_k_bf16);
                d.stage_k_out = n_out;
                if (eng->head_dim > 0) eng->ds_n_head_kv = n_out / eng->head_dim;
                return 0;
            case MUSE_SLOT_DS_V: {
                MuseRowSeg qkv_segs[3] = {
                    {nullptr, d.stage_q_bf16.data(), d.stage_q_out},
                    {nullptr, d.stage_k_bf16.data(), d.stage_k_out},
                    {w_f32, w_bf16, n_out}
                };
                int rc0 = eng->upload_banked_dense_segs(d.qkv, qkv_segs, 3, n_in, is_bfp8, 4u);
                MuseRowSeg kv_segs[2] = {
                    {nullptr, d.stage_k_bf16.data(), d.stage_k_out},
                    {w_f32, w_bf16, n_out}
                };
                int rc1 = eng->upload_banked_dense_segs(d.kv, kv_segs, 2, n_in, is_bfp8, 4u);
                std::vector<uint16_t>().swap(d.stage_q_bf16);
                std::vector<uint16_t>().swap(d.stage_k_bf16);
                return (rc0 != 0) ? rc0 : rc1;
            }
            case MUSE_SLOT_DS_O: return eng->upload_banked_dense(d.o, w_f32, w_bf16, n_out, n_in, is_bfp8, 4u);
            case MUSE_SLOT_DS_GATE:
                copy_bf16(d.stage_gate_bf16);
                d.stage_gate_out = n_out;
                d.stage_gate_in = n_in;
                return 0;
            case MUSE_SLOT_DS_UP: {
                int rc = eng->upload_banked_dense(d.ffn_gu, nullptr, d.stage_gate_bf16.data(), n_out, n_in, is_bfp8, 4u, true, w_f32, w_bf16);
                std::vector<uint16_t>().swap(d.stage_gate_bf16);
                return rc;
            }
            case MUSE_SLOT_DS_DOWN: {
                uint32_t down_sw = is_bfp8 ? 1u : 2u;
                return eng->upload_banked_dense(d.down, w_f32, w_bf16, n_out, n_in, is_bfp8, down_sw);
            }
            case MUSE_SLOT_DS_CONV_PROJ: return eng->upload_banked_dense(d.conv_proj, w_f32, w_bf16, n_out, n_in, is_bfp8, 2u);
            case MUSE_SLOT_DS_FFN_CONV_PROJ: return eng->upload_banked_dense(d.ffn_conv_proj, w_f32, w_bf16, n_out, n_in, is_bfp8, 2u);
            default: return -1;
        }
    }

    if (layer_idx < 0 || layer_idx >= eng->n_layers) return -1;
    auto& l = eng->layers[layer_idx];

    switch (slot_id) {
        case MUSE_SLOT_ATTN_Q: {
            copy_bf16(l.stage_q_bf16);
            if (l.interleaved_rope && !l.no_rope) {
                unpermute_rows_bf16(l.stage_q_bf16, n_out, n_in);
            }
            const char* dbg = std::getenv("RAD_TT_MUSE_DEBUG_L0");
            if (layer_idx == 0 && dbg && dbg[0] == '1' && n_out >= 4) {
                size_t cnt = 4u * static_cast<size_t>(n_in);
                eng->dbg_l0_q.resize(cnt);
                for (size_t i = 0u; i < cnt; ++i) eng->dbg_l0_q[i] = m_bf16_to_f32(l.stage_q_bf16[i]);
            }
            l.stage_q_out = n_out;
            l.stage_in = n_in;
            return 0;
        }
        case MUSE_SLOT_ATTN_GATE:
            copy_bf16(l.stage_gate_bf16);
            l.stage_gate_out = n_out;
            return 0;
        case MUSE_SLOT_ATTN_K:
            copy_bf16(l.stage_k_bf16);
            if (l.interleaved_rope && !l.no_rope) {
                unpermute_rows_bf16(l.stage_k_bf16, n_out, n_in);
            }
            l.stage_k_out = n_out;
            return 0;
        case MUSE_SLOT_ATTN_V: {
            MuseRowSeg segs[4] = {
                {nullptr, l.stage_q_bf16.data(), l.stage_q_out},
                {nullptr, l.stage_gate_bf16.data(), l.stage_gate_out},
                {nullptr, l.stage_k_bf16.data(), l.stage_k_out},
                {w_f32, w_bf16, n_out}
            };
            int rc = eng->upload_banked_dense_segs(l.qkvg, segs, 4, n_in, is_bfp8, 4u);
            std::vector<uint16_t>().swap(l.stage_q_bf16);
            std::vector<uint16_t>().swap(l.stage_gate_bf16);
            std::vector<uint16_t>().swap(l.stage_k_bf16);
            return rc;
        }
        case MUSE_SLOT_ATTN_O: {
            const char* dbg = std::getenv("RAD_TT_MUSE_DEBUG_L0");
            if (layer_idx == 0 && dbg && dbg[0] == '1' && n_out >= 4) {
                size_t cnt = 4u * static_cast<size_t>(n_in);
                eng->dbg_l0_o.resize(cnt);
                for (size_t i = 0u; i < cnt; ++i) eng->dbg_l0_o[i] = w_f32 ? w_f32[i] : m_bf16_to_f32(w_bf16[i]);
            }
            return eng->upload_banked_dense(l.o, w_f32, w_bf16, n_out, n_in, is_bfp8, 4u);
        }
        case MUSE_SLOT_FFN_GATE: {
            const char* dbg = std::getenv("RAD_TT_MUSE_DEBUG_L0");
            if (layer_idx == 0 && dbg && dbg[0] == '1' && n_out >= 4) {
                size_t cnt = 4u * static_cast<size_t>(n_in);
                eng->dbg_l0_gate.resize(cnt);
                for (size_t i = 0u; i < cnt; ++i) eng->dbg_l0_gate[i] = w_f32 ? w_f32[i] : m_bf16_to_f32(w_bf16[i]);
            }
            copy_bf16(l.stage_ffn_gate_bf16);
            l.stage_ffn_out = n_out;
            l.stage_ffn_in = n_in;
            return 0;
        }
        case MUSE_SLOT_FFN_UP: {
            const char* dbg = std::getenv("RAD_TT_MUSE_DEBUG_L0");
            if (layer_idx == 0 && dbg && dbg[0] == '1' && n_out >= 4) {
                size_t cnt = 4u * static_cast<size_t>(n_in);
                eng->dbg_l0_up.resize(cnt);
                for (size_t i = 0u; i < cnt; ++i) eng->dbg_l0_up[i] = w_f32 ? w_f32[i] : m_bf16_to_f32(w_bf16[i]);
            }
            int rc = eng->upload_banked_dense(l.ffn_gu, nullptr, l.stage_ffn_gate_bf16.data(), n_out, n_in, is_bfp8, 4u, true, w_f32, w_bf16);
            std::vector<uint16_t>().swap(l.stage_ffn_gate_bf16);
            return rc;
        }
        case MUSE_SLOT_FFN_DOWN: {
            const char* dbg = std::getenv("RAD_TT_MUSE_DEBUG_L0");
            if (layer_idx == 0 && dbg && dbg[0] == '1' && n_out >= 4) {
                size_t cnt = 4u * static_cast<size_t>(n_in);
                eng->dbg_l0_down.resize(cnt);
                for (size_t i = 0u; i < cnt; ++i) eng->dbg_l0_down[i] = w_f32 ? w_f32[i] : m_bf16_to_f32(w_bf16[i]);
            }
            uint32_t down_sw = is_bfp8 ? 1u : 2u;
            int rc = eng->upload_banked_dense(l.ffn_down, w_f32, w_bf16, n_out, n_in, is_bfp8, down_sw);
            if (rc == 0 && (((layer_idx + 1) % 10) == 0 || (layer_idx + 1) == eng->n_layers)) {
                double dram_gb = static_cast<double>(rad_tt_dram_bytes_allocated()) / (1024.0 * 1024.0 * 1024.0);
                std::fprintf(stderr, "rad-tt-muse: uploaded layer %d/%d (dram=%.2f GiB)\n", layer_idx + 1, eng->n_layers, dram_gb);
                std::fflush(stderr);
            }
            return rc;
        }
        default:
            return -1;
    }
}

int rad_tt_muse_upload_vec(int64_t handle, int layer_idx, int vec_id, const float* data, int n_elems) {
    auto* eng = muse_find(handle);
    if (!eng || !data || n_elems <= 0) return -1;
    if (vec_id == MUSE_VEC_OUT_NORM) return eng->upload_vec_buf(eng->out_norm, data, n_elems);
    if (vec_id == MUSE_VEC_DS_HID_NORM) return eng->upload_vec_buf(eng->ds_hid_norm, data, n_elems);
    if (vec_id == MUSE_VEC_DS_OUT_NORM) return eng->upload_vec_buf(eng->ds_out_norm, data, n_elems);
    if (vec_id >= MUSE_VEC_DS_IN_NORM && vec_id <= MUSE_VEC_DS_FFN_BASE_KERN) {
        if (layer_idx < 0) return -1;
        if (layer_idx >= static_cast<int>(eng->ds_layers.size())) {
            eng->ds_layers.resize(static_cast<size_t>(layer_idx + 1));
        }
        auto& d = eng->ds_layers[layer_idx];
        switch (vec_id) {
            case MUSE_VEC_DS_IN_NORM: return eng->upload_vec_buf(d.in_norm, data, n_elems);
            case MUSE_VEC_DS_POST_NORM: return eng->upload_vec_buf(d.post_norm, data, n_elems);
            case MUSE_VEC_DS_Q_NORM: return eng->upload_vec_buf(d.q_norm, data, n_elems);
            case MUSE_VEC_DS_K_NORM: return eng->upload_vec_buf(d.k_norm, data, n_elems);
            case MUSE_VEC_DS_BASE_KERN: return eng->upload_vec_buf(d.base_kern, data, n_elems);
            case MUSE_VEC_DS_FFN_BASE_KERN: return eng->upload_vec_buf(d.ffn_base_kern, data, n_elems);
            default: return -1;
        }
    }
    if (layer_idx < 0 || layer_idx >= eng->n_layers) return -1;
    auto& l = eng->layers[layer_idx];
    switch (vec_id) {
        case MUSE_VEC_ATTN_NORM: return eng->upload_vec_buf(l.attn_norm, data, n_elems);
        case MUSE_VEC_POST_ATTN_NORM: return eng->upload_vec_buf(l.post_attn_norm, data, n_elems);
        case MUSE_VEC_FFN_NORM: return eng->upload_vec_buf(l.ffn_norm, data, n_elems);
        case MUSE_VEC_POST_FFN_NORM: return eng->upload_vec_buf(l.post_ffn_norm, data, n_elems);
        case MUSE_VEC_Q_NORM: {
            const float* src_p = data;
            std::vector<float> tmp;
            if (l.interleaved_rope && !l.no_rope && n_elems == eng->head_dim && (n_elems & 1) == 0) {
                tmp.resize(static_cast<size_t>(n_elems));
                int half = n_elems / 2;
                for (int j = 0; j < half; ++j) {
                    tmp[j] = data[2 * j];
                    tmp[half + j] = data[2 * j + 1];
                }
                src_p = tmp.data();
            }
            const char* dbg = std::getenv("RAD_TT_MUSE_DEBUG_L0");
            if (dbg && dbg[0] == '1') {
                if (layer_idx == 0) eng->dbg_l0_qn.assign(src_p, src_p + n_elems);
                else if (layer_idx == 3) eng->dbg_l3_qn.assign(src_p, src_p + n_elems);
            }
            return eng->upload_vec_buf(l.q_norm, src_p, n_elems);
        }
        case MUSE_VEC_K_NORM: {
            const float* src_p = data;
            std::vector<float> tmp;
            if (l.interleaved_rope && !l.no_rope && n_elems == eng->head_dim && (n_elems & 1) == 0) {
                tmp.resize(static_cast<size_t>(n_elems));
                int half = n_elems / 2;
                for (int j = 0; j < half; ++j) {
                    tmp[j] = data[2 * j];
                    tmp[half + j] = data[2 * j + 1];
                }
                src_p = tmp.data();
            }
            const char* dbg = std::getenv("RAD_TT_MUSE_DEBUG_L0");
            if (dbg && dbg[0] == '1') {
                if (layer_idx == 0) eng->dbg_l0_kn.assign(src_p, src_p + n_elems);
                else if (layer_idx == 3) eng->dbg_l3_kn.assign(src_p, src_p + n_elems);
            }
            return eng->upload_vec_buf(l.k_norm, src_p, n_elems);
        }
        default: return -1;
    }
}

int rad_tt_muse_upload_ds_selector(
    int64_t handle,
    const uint16_t* pred_cb_bf16,
    const uint16_t* succ_cb_bf16,
    int vocab,
    int rank,
    float softcap
) {
    auto* eng = muse_find(handle);
    if (!eng || !pred_cb_bf16 || !succ_cb_bf16 || vocab <= 0 || rank <= 0) return -1;
    size_t cnt = static_cast<size_t>(vocab) * static_cast<size_t>(rank);
    eng->ds_pred_cb.assign(pred_cb_bf16, pred_cb_bf16 + cnt);
    eng->ds_succ_cb.assign(succ_cb_bf16, succ_cb_bf16 + cnt);
    eng->ds_vocab = vocab;
    eng->ds_rank = rank;
    eng->ds_softcap = softcap;
    return 0;
}

int rad_tt_muse_upload_ds_lm_head(
    int64_t handle,
    const uint16_t* w_bf16,
    const int32_t* id_map,
    int n_sub,
    int n_in,
    int fmt_bfp8
) {
    auto* eng = muse_find(handle);
    if (!eng || !w_bf16 || !id_map || n_sub <= 0 || n_in <= 0) return -1;
    eng->ds_lm_id_map.assign(id_map, id_map + n_sub);
    return eng->upload_banked_dense(eng->ds_lm_head, nullptr, w_bf16, n_sub, n_in, fmt_bfp8 != 0, 4u);
}

int rad_tt_muse_finalize(
    int64_t handle,
    int has_dstreamer,
    int ds_n_layers,
    const int* tap_layers,
    int n_taps,
    int ds_k,
    int ds_group_size,
    int ds_mask_id
) {
    auto* eng = muse_find(handle);
    if (!eng) return -1;
    std::lock_guard<std::mutex> elk(eng->exec_mtx);
    eng->has_dstreamer = (has_dstreamer != 0);
    eng->ds_n_layers = ds_n_layers;
    eng->ds_k = (ds_k > 0) ? ds_k : 8;
    eng->ds_group_size = (ds_group_size > 0) ? ds_group_size : 32;
    eng->ds_mask_id = ds_mask_id;
    eng->tap_layers.clear();
    eng->layer_to_tap.clear();
    if (tap_layers && n_taps > 0) {
        for (int i = 0; i < n_taps; ++i) {
            eng->tap_layers.push_back(tap_layers[i]);
            eng->layer_to_tap[tap_layers[i]] = i;
        }
    }

    auto& cq = eng->dev->mesh_command_queue(0);
    distributed::Finish(cq);
    eng->release_all_traces();
    eng->decode_cache.clear();
    eng->prefill_cache.clear();
    eng->commit_cache.clear();
    eng->ds_draft_cache.clear();
    eng->ds_sync_cache.clear();
    eng->ds_draft_multi_cache.clear();
    eng->ds_sync_multi_cache.clear();

    uint32_t max_mt = M_PREFILL_CHUNK / 32u;
    uint32_t et = eng->embd_tiles();
    uint32_t ft = eng->ff_tiles();
    uint32_t q_nt = static_cast<uint32_t>((eng->n_head * eng->head_dim) / 32);
    uint32_t kv_nt = static_cast<uint32_t>((eng->n_head_kv * eng->head_dim) / 32);

    if (!eng->finalized) {
        auto rope_tab = m_build_rope_table_128(eng->rope_theta);
        eng->cos_sin_rope_buf = m_make_dram(eng->dev, rope_tab.size() * 2u, MUSE_TILE_BF16);
        {
            std::vector<uint32_t> w(rope_tab.size() / 2u, 0u);
            std::memcpy(w.data(), rope_tab.data(), rope_tab.size() * 2u);
            distributed::EnqueueWriteMeshBuffer(cq, eng->cos_sin_rope_buf, w, true);
        }

        auto fwht_tab = m_build_fwht_h32();
        eng->fwht_h32_buf = m_make_dram(eng->dev, fwht_tab.size() * 2u, MUSE_TILE_BF16);
        {
            std::vector<uint32_t> w(fwht_tab.size() / 2u, 0u);
            std::memcpy(w.data(), fwht_tab.data(), fwht_tab.size() * 2u);
            distributed::EnqueueWriteMeshBuffer(cq, eng->fwht_h32_buf, w, true);
        }

        eng->ctrl_buf = m_make_dram(eng->dev, sizeof(MuseCtrlHeader), MUSE_CTRL_PAGE_BYTES);
        eng->embd_in_1t_buf = m_make_dram(eng->dev, static_cast<uint64_t>(et) * MUSE_TILE_BF16, MUSE_TILE_BF16);
        eng->x_buf = m_make_dram(eng->dev, static_cast<uint64_t>(max_mt) * et * MUSE_TILE_BF16, MUSE_TILE_BF16);
        for (auto& s : eng->embd_stage_1t_ring) {
            s.assign(static_cast<size_t>(et) * (MUSE_TILE_BF16 / 4u), 0u);
        }
        for (auto& s : eng->embd_stage_pf_ring) {
            s.assign(static_cast<size_t>(max_mt) * et * (MUSE_TILE_BF16 / 4u), 0u);
        }
        eng->y_buf = m_make_dram(eng->dev, static_cast<uint64_t>(max_mt) * et * MUSE_TILE_BF16, MUSE_TILE_BF16);
        eng->y_pf_buf = m_make_dram(eng->dev, static_cast<uint64_t>(max_mt) * et * MUSE_TILE_BFP8, MUSE_TILE_BFP8);
        eng->delta_buf = m_make_dram(eng->dev, static_cast<uint64_t>(max_mt) * et * MUSE_TILE_BF16, MUSE_TILE_BF16);
        eng->q_buf = m_make_dram(eng->dev, static_cast<uint64_t>(max_mt) * q_nt * MUSE_TILE_BF16, MUSE_TILE_BF16);
        eng->gate_buf = m_make_dram(eng->dev, static_cast<uint64_t>(max_mt) * q_nt * MUSE_TILE_BF16, MUSE_TILE_BF16);
        eng->k_buf = m_make_dram(eng->dev, static_cast<uint64_t>(max_mt) * kv_nt * MUSE_TILE_BF16, MUSE_TILE_BF16);
        eng->v_buf = m_make_dram(eng->dev, static_cast<uint64_t>(max_mt) * kv_nt * MUSE_TILE_BF16, MUSE_TILE_BF16);
        eng->attn_out_buf = m_make_dram(eng->dev, static_cast<uint64_t>(max_mt) * q_nt * MUSE_TILE_BF16, MUSE_TILE_BF16);
        eng->attn_out_pf_buf = m_make_dram(eng->dev, static_cast<uint64_t>(max_mt) * q_nt * MUSE_TILE_BFP8, MUSE_TILE_BFP8);
        eng->ffn_act_buf = m_make_dram(eng->dev, static_cast<uint64_t>(max_mt) * ft * MUSE_TILE_BF16, MUSE_TILE_BF16);
        eng->ffn_act_pf_buf = m_make_dram(eng->dev, static_cast<uint64_t>(max_mt) * ft * MUSE_TILE_BFP8, MUSE_TILE_BFP8);
        m_zero_buf(cq, eng->y_buf);
        m_zero_buf(cq, eng->y_pf_buf);
        m_zero_buf(cq, eng->delta_buf);
        m_zero_buf(cq, eng->q_buf);
        m_zero_buf(cq, eng->gate_buf);
        m_zero_buf(cq, eng->k_buf);
        m_zero_buf(cq, eng->v_buf);
        m_zero_buf(cq, eng->attn_out_buf);
        m_zero_buf(cq, eng->attn_out_pf_buf);
        m_zero_buf(cq, eng->ffn_act_buf);
        m_zero_buf(cq, eng->ffn_act_pf_buf);

        eng->tree_k_buf = m_make_dram(eng->dev, static_cast<uint64_t>(eng->n_layers) * 8u * MUSE_TILE_BF16, MUSE_TILE_BF16);
        eng->tree_v_buf = m_make_dram(eng->dev, static_cast<uint64_t>(eng->n_layers) * 8u * MUSE_TILE_BF16, MUSE_TILE_BF16);
        eng->lm_in_1t_buf = m_make_dram(eng->dev, static_cast<uint64_t>(et) * MUSE_TILE_BF16, MUSE_TILE_BF16);
        eng->lm_out_buf = m_make_dram(eng->dev, sizeof(MuseLmHeadOut), sizeof(MuseLmHeadOut));

        if (eng->n_glob_layers > 0u) {
            uint64_t mpt_bytes = static_cast<uint64_t>(MUSE_MAX_SEQS) * eng->n_glob_layers * MUSE_KV_PAGE_TABLE_BYTES;
            eng->multi_kvpt_buf = m_make_dram(eng->dev, mpt_bytes, MUSE_KV_PAGE_TABLE_BYTES);
            eng->multi_kvpt_host.assign(static_cast<size_t>(mpt_bytes / 4u), 0u);
        }
        if (eng->n_swa_layers > 0u) {
            uint64_t spt_bytes = static_cast<uint64_t>(eng->n_swa_layers) * MUSE_KV_PAGE_TABLE_BYTES;
            eng->multi_swapt_buf = m_make_dram(eng->dev, spt_bytes, MUSE_KV_PAGE_TABLE_BYTES);
            eng->multi_swapt_host.assign(static_cast<size_t>(spt_bytes / 4u), 0u);
        }
        for (auto& cw : eng->ctrl_stage_ring) {
            cw.assign((sizeof(MuseCtrlHeader) + 3u) / 4u, 0u);
        }
        eng->lm_out_words.assign((sizeof(MuseLmHeadOut) + 3u) / 4u, 0u);

        for (int li = 0; li < eng->n_layers; ++li) {
            auto& l = eng->layers[li];
            if (!l.q_norm.loaded) {
                std::vector<float> qn(static_cast<size_t>(eng->head_dim), eng->qk_scale_factor);
                eng->upload_vec_buf(l.q_norm, qn.data(), eng->head_dim);
            }
            if (!l.k_norm.loaded) {
                std::vector<float> kn(static_cast<size_t>(eng->head_dim), 1.0f);
                eng->upload_vec_buf(l.k_norm, kn.data(), eng->head_dim);
            }
            if (!l.post_attn_norm.loaded) {
                std::vector<float> ones(static_cast<size_t>(eng->n_embd), 1.0f);
                eng->upload_vec_buf(l.post_attn_norm, ones.data(), eng->n_embd);
            }
            if (!l.post_ffn_norm.loaded) {
                std::vector<float> ones(static_cast<size_t>(eng->n_embd), 1.0f);
                eng->upload_vec_buf(l.post_ffn_norm, ones.data(), eng->n_embd);
            }
        }
    }

    if (eng->has_dstreamer && !eng->tap_layers.empty()) {
        uint32_t ds_q_nt = static_cast<uint32_t>(eng->ds_n_head > 0 ? eng->ds_n_head : eng->n_head) * 4u;
        uint32_t ds_kv_nt = static_cast<uint32_t>(eng->ds_n_head_kv > 0 ? eng->ds_n_head_kv : eng->n_head_kv) * 4u;
        uint32_t ds_ft = ft;
        for (const auto& d : eng->ds_layers) {
            if (d.ffn_gu.loaded && (d.ffn_gu.nt / 2u) > ds_ft) {
                ds_ft = d.ffn_gu.nt / 2u;
            }
        }
        uint32_t gs = static_cast<uint32_t>(eng->ds_group_size > 0 ? eng->ds_group_size : 32);
        uint32_t n_groups = std::max<uint32_t>(1u, static_cast<uint32_t>(eng->n_embd) / gs);
        uint32_t dyn_nt = (4u * n_groups + 31u) / 32u;
        uint32_t hp_nt = static_cast<uint32_t>((std::max(64, eng->ds_rank) + 31) / 32);

        eng->tap_bufs.resize(eng->tap_layers.size());
        for (size_t i = 0u; i < eng->tap_layers.size(); ++i) {
            if (!eng->tap_bufs[i]) {
                eng->tap_bufs[i] = m_make_dram(eng->dev, static_cast<uint64_t>(max_mt) * et * MUSE_TILE_BF16, MUSE_TILE_BF16);
                m_zero_buf(cq, eng->tap_bufs[i]);
            }
        }
        if (!eng->ds_x_buf) eng->ds_x_buf = m_make_dram(eng->dev, static_cast<uint64_t>(et) * MUSE_TILE_BF16, MUSE_TILE_BF16);
        if (!eng->ds_x_next_buf) eng->ds_x_next_buf = m_make_dram(eng->dev, static_cast<uint64_t>(et) * MUSE_TILE_BF16, MUSE_TILE_BF16);
        if (!eng->ds_conv_buf) eng->ds_conv_buf = m_make_dram(eng->dev, static_cast<uint64_t>(et) * MUSE_TILE_BF16, MUSE_TILE_BF16);
        if (!eng->ds_dyn_buf) eng->ds_dyn_buf = m_make_dram(eng->dev, static_cast<uint64_t>(dyn_nt) * MUSE_TILE_BF16, MUSE_TILE_BF16);
        if (!eng->ds_y_buf) eng->ds_y_buf = m_make_dram(eng->dev, static_cast<uint64_t>(et) * MUSE_TILE_BF16, MUSE_TILE_BF16);
        if (!eng->ds_delta_buf) eng->ds_delta_buf = m_make_dram(eng->dev, static_cast<uint64_t>(et) * MUSE_TILE_BF16, MUSE_TILE_BF16);
        if (!eng->ds_act_buf) eng->ds_act_buf = m_make_dram(eng->dev, static_cast<uint64_t>(ds_ft) * MUSE_TILE_BF16, MUSE_TILE_BF16);
        if (!eng->ds_q_buf) eng->ds_q_buf = m_make_dram(eng->dev, static_cast<uint64_t>(ds_q_nt) * MUSE_TILE_BF16, MUSE_TILE_BF16);
        if (!eng->ds_k_buf) eng->ds_k_buf = m_make_dram(eng->dev, static_cast<uint64_t>(max_mt) * ds_kv_nt * MUSE_TILE_BF16, MUSE_TILE_BF16);
        if (!eng->ds_k_rot_buf) eng->ds_k_rot_buf = m_make_dram(eng->dev, static_cast<uint64_t>(max_mt) * ds_kv_nt * MUSE_TILE_BF16, MUSE_TILE_BF16);
        if (!eng->ds_v_buf) eng->ds_v_buf = m_make_dram(eng->dev, static_cast<uint64_t>(max_mt) * ds_kv_nt * MUSE_TILE_BF16, MUSE_TILE_BF16);
        if (!eng->ds_attn_buf) eng->ds_attn_buf = m_make_dram(eng->dev, static_cast<uint64_t>(ds_q_nt) * MUSE_TILE_BF16, MUSE_TILE_BF16);
        if (!eng->ds_ctx_a_buf) eng->ds_ctx_a_buf = m_make_dram(eng->dev, static_cast<uint64_t>(max_mt) * et * MUSE_TILE_BF16, MUSE_TILE_BF16);
        if (!eng->ds_ctx_b_buf) eng->ds_ctx_b_buf = m_make_dram(eng->dev, static_cast<uint64_t>(max_mt) * et * MUSE_TILE_BF16, MUSE_TILE_BF16);
        if (!eng->ds_h_proj_buf) eng->ds_h_proj_buf = m_make_dram(eng->dev, static_cast<uint64_t>(hp_nt) * MUSE_TILE_BF16, MUSE_TILE_BF16);
        if (eng->ds_n_layers > 0 && !eng->multi_ds_pt_buf) {
            uint64_t dpt_bytes = static_cast<uint64_t>(eng->ds_n_layers) * MUSE_KV_PAGE_TABLE_BYTES;
            eng->multi_ds_pt_buf = m_make_dram(eng->dev, dpt_bytes, MUSE_KV_PAGE_TABLE_BYTES);
            eng->multi_ds_pt_host.assign(static_cast<size_t>(dpt_bytes / 4u), 0u);
        }

        for (int dl = 0; dl < eng->ds_n_layers && dl < static_cast<int>(eng->ds_layers.size()); ++dl) {
            auto& d = eng->ds_layers[dl];
            if (!d.q_norm.loaded) {
                std::vector<float> ones(static_cast<size_t>(eng->head_dim), 1.0f);
                eng->upload_vec_buf(d.q_norm, ones.data(), eng->head_dim);
            }
            if (!d.k_norm.loaded) {
                std::vector<float> ones(static_cast<size_t>(eng->head_dim), 1.0f);
                eng->upload_vec_buf(d.k_norm, ones.data(), eng->head_dim);
            }
        }
        for (int sid = 0; sid < static_cast<int>(MUSE_MAX_SEQS); ++sid) {
            if (eng->seqs[sid].initialized) {
                eng->ensure_seq_ds_rings(sid);
            }
        }
    }

    eng->init_seq_state(0);
    eng->finalized = true;
    return 0;
}

int rad_tt_muse_set_ds_causal(int64_t handle, int causal_block) {
    auto* eng = muse_find(handle);
    if (!eng) return -1;
    eng->ds_causal_block = (causal_block != 0) ? 1u : 0u;
    return 0;
}

int rad_tt_muse_set_kv_tq_bits(int64_t handle, int kv_tq_bits) {
    auto* eng = muse_find(handle);
    if (!eng) return -1;
    eng->kv_tq_bits = (kv_tq_bits == 4) ? 4 : 0;
    return 0;
}

int rad_tt_muse_reset_seq(int64_t handle, int seq_id) {
    auto* eng = muse_find(handle);
    if (!eng || seq_id < 0 || seq_id >= static_cast<int>(MUSE_MAX_SEQS)) return -1;
    std::lock_guard<std::mutex> elk(eng->exec_mtx);
    eng->init_seq_state(seq_id);
    eng->seqs[seq_id].ds_kv_synced_pos = 0;
    return 0;
}

int rad_tt_muse_prefill(
    int64_t handle,
    int seq_id,
    const int32_t* tok_ids,
    int n_tok,
    int pos0,
    int32_t* out_first_tok
) {
    auto* eng = muse_find(handle);
    if (!eng || !tok_ids || n_tok <= 0 || !out_first_tok || seq_id < 0 || seq_id >= static_cast<int>(MUSE_MAX_SEQS)) return -1;
    try {
        MuseOpGuard og(eng->dev_id);
        std::lock_guard<std::mutex> elk(eng->exec_mtx);
        eng->init_seq_state(seq_id);
        eng->ensure_global_kv_slabs(seq_id, static_cast<uint32_t>(pos0 + n_tok + 64));

        if (!eng->debug_pf_done && pos0 == 0 && n_tok >= 6 && tok_ids[0] != tok_ids[1]) {
            const char* dbg = std::getenv("RAD_TT_MUSE_DEBUG_L0");
            if (dbg && dbg[0] == '1') {
                eng->debug_pf_done = true;
                eng->run_debug_pf_check(seq_id, tok_ids, 6);
            }
        }

        int off = 0;
        MuseLmHeadOut lm_out{};
        while (off < n_tok) {
            int chunk = std::min<int>(n_tok - off, static_cast<int>(M_PREFILL_CHUNK));
            bool is_last = (off + chunk == n_tok);
            uint32_t mt = static_cast<uint32_t>((chunk + 31) / 32);

            MuseCtrlHeader hdr{};
            hdr.m_tokens = static_cast<uint32_t>(chunk);
            hdr.pos0 = static_cast<uint32_t>(pos0 + off);
            hdr.kv_len = static_cast<uint32_t>(pos0 + off);
            hdr.is_tree = 0u;
            hdr.ctrl_flags = 0u;
            for (int i = 0; i < chunk; ++i) {
                hdr.tok_ids[i] = tok_ids[off + i];
                hdr.pos_ids[i] = pos0 + off + i;
            }
            const char* pf_env = std::getenv("RAD_TT_MUSE_PROF");
            const bool do_phase_prof = (pf_env && pf_env[0] == '1' && mt >= 8u);
            const bool aligned_kv = (((pos0 + off) & 31) == 0);
            uint64_t key = (static_cast<uint64_t>(seq_id) << 32) | (static_cast<uint64_t>(mt) << 16) |
                           (is_last ? 0x8000u : 0u) | (aligned_kv ? 0x4000u : 0u);
            auto it = eng->prefill_cache.find(key);
            if (it == eng->prefill_cache.end()) {
                eng->release_traces_for_alloc();
                it = eng->prefill_cache.emplace(key, eng->build_prefill_pack(seq_id, mt, is_last, aligned_kv)).first;
            }
            auto t0 = std::chrono::steady_clock::now();
            eng->write_ctrl(hdr);
            const bool dev_embd_pf = (mt >= 2u && eng->tok_embd_lo_buf && eng->tok_embd_hi_buf);
            if (!dev_embd_pf) {
                eng->write_embd_tokens(tok_ids + off, chunk, mt);
            }
            auto t1 = std::chrono::steady_clock::now();
            const bool pf_trace_all = m_env_flag("RAD_TT_MUSE_PF_TRACE_ALL", true);
            const bool allow_pf_trace = aligned_kv && (
                (pf_trace_all && mt >= 16u && n_tok >= 512) ||
                (!is_last && mt == (M_PREFILL_CHUNK / 32u) && n_tok >= static_cast<int>(M_PREFILL_CHUNK * 2u)));
            if (!eng->prof_pf_done && mt >= 8u && it->second.binaries_warmed) {
                if (do_phase_prof) {
                    eng->prof_pf_done = true;
                    eng->execute_pack_prof(it->second, "prefill_warm", static_cast<uint32_t>(chunk));
                } else {
                    eng->execute_pack(it->second, allow_pf_trace);
                }
            } else {
                eng->execute_pack(it->second, allow_pf_trace);
            }
            auto t2 = std::chrono::steady_clock::now();
            if (is_last) {
                const bool rescore = eng->use_lm_rescore();
                eng->read_lm_out(lm_out, !rescore, false);
                if (rescore) {
                    eng->rescore_lm_out(lm_out, 1u);
                }
                *out_first_tok = lm_out.pred_toks[0];
            }
            auto t3 = std::chrono::steady_clock::now();
            if (off + chunk > n_tok - static_cast<int>(M_DS_RING_CAP)) {
                eng->sync_ds_context(seq_id, pos0 + off, chunk, false, mt);
            }
            auto t4 = std::chrono::steady_clock::now();
            if (do_phase_prof) {
                double ms_emb = std::chrono::duration<double, std::milli>(t1 - t0).count();
                double ms_exe = std::chrono::duration<double, std::milli>(t2 - t1).count();
                double ms_lm = std::chrono::duration<double, std::milli>(t3 - t2).count();
                double ms_ds = std::chrono::duration<double, std::milli>(t4 - t3).count();
                std::fprintf(stderr, "rad-tt-muse[PF_PHASE] chunk=%d pos0=%d mt=%u emb=%.1fms exe=%.1fms lm=%.1fms ds=%.1fms\n",
                    chunk, pos0 + off, mt, ms_emb, ms_exe, ms_lm, ms_ds);
                std::fflush(stderr);
            }
            off += chunk;
        }
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "rad-tt-muse: EXCEPTION in rad_tt_muse_prefill: %s\n", ex.what());
        return -1;
    }
}

int rad_tt_muse_step_decode(
    int64_t handle,
    int seq_id,
    int32_t tok_id,
    int pos,
    int32_t* out_next_tok
) {
    auto* eng = muse_find(handle);
    if (!eng || !out_next_tok || seq_id < 0 || seq_id >= static_cast<int>(MUSE_MAX_SEQS)) return -1;
    try {
        MuseOpGuard og(eng->dev_id);
        std::lock_guard<std::mutex> elk(eng->exec_mtx);
        eng->init_seq_state(seq_id);
        eng->ensure_global_kv_slabs(seq_id, static_cast<uint32_t>(pos + 64));

        MuseCtrlHeader hdr{};
        hdr.m_tokens = 1u;
        hdr.pos0 = static_cast<uint32_t>(pos);
        hdr.kv_len = static_cast<uint32_t>(pos);
        hdr.is_tree = 0u;
        hdr.ctrl_flags = 0u;
        hdr.tok_ids[0] = tok_id;
        hdr.pos_ids[0] = pos;
        eng->write_ctrl(hdr);
        eng->write_embd_tokens(&tok_id, 1, 1u);

        if (!eng->debug_l0_done) {
            const char* dbg = std::getenv("RAD_TT_MUSE_DEBUG_L0");
            if (dbg && dbg[0] == '1') {
                eng->debug_l0_done = true;
                eng->run_debug_l0_decode(seq_id, tok_id, pos);
                MuseLmHeadOut lm_out{};
                eng->read_lm_out(lm_out, false);
                *out_next_tok = lm_out.top16_ids[0][0];
                return 0;
            }
        }

        uint64_t key = (static_cast<uint64_t>(seq_id) << 32) | 1u;
        auto it = eng->decode_cache.find(key);
        if (it == eng->decode_cache.end()) {
            it = eng->decode_cache.emplace(key, eng->build_decode_pack(seq_id, 1u, false)).first;
        }
        if (!eng->prof_dec_done && it->second.has_trace) {
            const char* pf = std::getenv("RAD_TT_MUSE_PROF");
            if (pf && pf[0] == '1') {
                eng->prof_dec_done = true;
                eng->execute_pack_prof(it->second, "decode", 1u);
            } else {
                eng->execute_pack(it->second, true);
            }
        } else {
            eng->execute_pack(it->second, true);
        }
        MuseLmHeadOut lm_out{};
        const bool rescore = eng->use_lm_rescore();
        eng->read_lm_out(lm_out, !rescore, false);
        if (rescore) {
            eng->rescore_lm_out(lm_out, 1u);
        }
        eng->sync_ds_context(seq_id, pos, 1, false, 1u);
        *out_next_tok = lm_out.pred_toks[0];
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "rad-tt-muse: EXCEPTION in rad_tt_muse_step_decode: %s\n", ex.what());
        return -1;
    }
}

int rad_tt_muse_step_decode_batch(
    int64_t handle,
    const int32_t* seq_ids,
    const int32_t* tok_ids,
    const int32_t* poss,
    int b,
    int32_t* out_next_toks
) {
    auto* eng = muse_find(handle);
    if (!eng || !seq_ids || !tok_ids || !poss || !out_next_toks || b <= 0 || b > 16) return -1;
    if (b == 1) {
        return rad_tt_muse_step_decode(handle, seq_ids[0], tok_ids[0], poss[0], out_next_toks);
    }
    try {
        MuseOpGuard og(eng->dev_id);
        std::lock_guard<std::mutex> elk(eng->exec_mtx);
        MuseCtrlHeader hdr{};
        hdr.m_tokens = static_cast<uint32_t>(b);
        hdr.is_tree = 0u;
        hdr.ctrl_flags = MUSE_CTRL_FLAG_MULTI_SEQ;
        for (int i = 0; i < b; ++i) {
            int sid = seq_ids[i];
            if (sid < 0 || sid >= static_cast<int>(MUSE_MAX_SEQS)) return -1;
            eng->init_seq_state(sid);
            eng->ensure_global_kv_slabs(sid, static_cast<uint32_t>(poss[i] + 64));
            hdr.tok_ids[i] = tok_ids[i];
            hdr.pos_ids[i] = poss[i];
            hdr.row_seq[i] = static_cast<uint32_t>(sid);
            hdr.row_kv_len[i] = static_cast<uint32_t>(std::max(0, poss[i]));
        }
        eng->write_ctrl(hdr);
        eng->write_embd_tokens(tok_ids, b, 1u);

        uint64_t key = (0xFFFFULL << 32) | static_cast<uint64_t>(b);
        auto it = eng->decode_cache.find(key);
        if (it == eng->decode_cache.end()) {
            it = eng->decode_cache.emplace(key, eng->build_decode_pack(0, static_cast<uint32_t>(b), true)).first;
        }
        if (!eng->prof_dec_done && it->second.has_trace) {
            const char* pf = std::getenv("RAD_TT_MUSE_PROF");
            if (pf && pf[0] == '1') {
                eng->prof_dec_done = true;
                eng->execute_pack_prof(it->second, "decode", 1u);
            } else {
                eng->execute_pack(it->second, true);
            }
        } else {
            eng->execute_pack(it->second, true);
        }
        MuseLmHeadOut lm_out{};
        const bool rescore = eng->use_lm_rescore();
        eng->read_lm_out(lm_out, !rescore, false);
        if (rescore) {
            eng->rescore_lm_out(lm_out, static_cast<uint32_t>(b));
        }
        for (int i = 0; i < b; ++i) {
            out_next_toks[i] = lm_out.pred_toks[i];
        }
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "rad-tt-muse: EXCEPTION in rad_tt_muse_step_decode_batch: %s\n", ex.what());
        return -1;
    }
}

int rad_tt_muse_step_decode_batch_spec(
    int64_t handle,
    const int32_t* seq_ids,
    const int32_t* tok_ids,
    const int32_t* pos0s,
    const int32_t* n_toks_per_seq,
    int n_seqs,
    int32_t* out_preds
) {
    auto* eng = muse_find(handle);
    if (!eng || !seq_ids || !tok_ids || !pos0s || !n_toks_per_seq || !out_preds || n_seqs <= 0 || n_seqs > 8) {
        return -1;
    }
    int total_rows = 0;
    for (int i = 0; i < n_seqs; ++i) {
        int ki = n_toks_per_seq[i];
        if (ki <= 0 || ki > 4) return -1;
        total_rows += ki;
    }
    if (total_rows <= 0 || total_rows > 32) return -1;
    try {
        MuseOpGuard og(eng->dev_id);
        std::lock_guard<std::mutex> elk(eng->exec_mtx);
        MuseCtrlHeader hdr{};
        hdr.m_tokens = static_cast<uint32_t>(total_rows);
        hdr.is_tree = 1u;
        hdr.ctrl_flags = MUSE_CTRL_FLAG_MULTI_SEQ | MUSE_CTRL_FLAG_PAIR;
        int32_t flat_toks[32]{};
        int row = 0;
        eng->last_spec_n_seqs = n_seqs;
        eng->last_spec_total_rows = total_rows;
        for (int i = 0; i < n_seqs; ++i) {
            int sid = seq_ids[i];
            if (sid < 0 || sid >= static_cast<int>(MUSE_MAX_SEQS)) return -1;
            int ki = n_toks_per_seq[i];
            int p0 = std::max(0, pos0s[i]);
            eng->last_spec_seq_ids[i] = sid;
            eng->last_spec_pos0s[i] = p0;
            eng->last_spec_n_toks[i] = ki;
            eng->init_seq_state(sid);
            eng->ensure_global_kv_slabs(sid, static_cast<uint32_t>(p0 + ki + 64));
            int r0 = row;
            for (int j = 0; j < ki; ++j) {
                int32_t tk = tok_ids[row];
                flat_toks[row] = tk;
                hdr.tok_ids[row] = tk;
                hdr.pos_ids[row] = p0 + j;
                hdr.row_seq[row] = static_cast<uint32_t>(sid);
                hdr.row_kv_len[row] = static_cast<uint32_t>(p0 + j);
                hdr.anc_mask[row] = (((1ULL << (j + 1)) - 1ULL) << r0);
                eng->last_spec_row_pos[row] = p0 + j;
                ++row;
            }
        }
        eng->write_ctrl(hdr);
        eng->write_embd_tokens(flat_toks, total_rows, 1u);

        uint32_t bucket_b = (total_rows <= 16) ? 16u : 32u;
        uint64_t key = (0xFFFFULL << 32) | 0x20000ULL | static_cast<uint64_t>(bucket_b);
        auto it = eng->decode_cache.find(key);
        if (it == eng->decode_cache.end()) {
            it = eng->decode_cache.emplace(key, eng->build_decode_pack(0, bucket_b, true)).first;
        }
        eng->execute_pack(it->second, true);
        MuseLmHeadOut lm_out{};
        const bool rescore = eng->use_lm_rescore();
        eng->read_lm_out(lm_out, !rescore, false);
        if (rescore) {
            eng->rescore_lm_out(lm_out, static_cast<uint32_t>(total_rows));
        }
        for (int i = 0; i < total_rows; ++i) {
            out_preds[i] = lm_out.pred_toks[i];
        }
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "rad-tt-muse: EXCEPTION in rad_tt_muse_step_decode_batch_spec: %s\n", ex.what());
        return -1;
    }
}

int rad_tt_muse_commit_batch_spec(int64_t handle, const int32_t* seq_ids, const int32_t* acc_lens, int n_seqs) {
    auto* eng = muse_find(handle);
    if (!eng || !seq_ids || !acc_lens || n_seqs <= 0 || n_seqs > 8) return -1;
    if (!eng->has_dstreamer || eng->ds_n_layers <= 0) return 0;
    try {
        MuseOpGuard og(eng->dev_id);
        std::lock_guard<std::mutex> elk(eng->exec_mtx);
        if (eng->last_spec_n_seqs != n_seqs) {
            return 0;
        }
        MuseCtrlHeader hdr{};
        for (int r = 0; r < eng->last_spec_total_rows && r < 32; ++r) {
            hdr.pos_ids[r] = eng->last_spec_row_pos[r];
        }
        int step = 0;
        int row_base = 0;
        int max_row = 0;
        for (int i = 0; i < n_seqs; ++i) {
            int sid = seq_ids[i];
            if (sid < 0 || sid >= static_cast<int>(MUSE_MAX_SEQS)) return -1;
            eng->ensure_seq_ds_rings(sid);
            int ki = eng->last_spec_n_toks[i];
            int p0 = eng->last_spec_pos0s[i];
            int acc = std::clamp(acc_lens[i], 1, std::max(1, ki));
            for (int j = 0; j < acc && step < 32; ++j) {
                int r_idx = row_base + j;
                hdr.parent[step] = r_idx;
                hdr.row_seq[step] = static_cast<uint32_t>(sid);
                hdr.row_kv_len[step] = static_cast<uint32_t>(p0 + j);
                if (r_idx > max_row) max_row = r_idx;
                ++step;
            }
            eng->seqs[sid].ds_kv_synced_pos = p0 + acc;
            row_base += ki;
        }
        if (step <= 0) return 0;
        hdr.m_tokens = static_cast<uint32_t>(step);
        eng->write_ctrl(hdr);
        uint32_t dec_tall = (max_row < 16) ? 16u : 32u;
        eng->sync_ds_context_multi(dec_tall);
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "rad-tt-muse: EXCEPTION in rad_tt_muse_commit_batch_spec: %s\n", ex.what());
        return -1;
    }
}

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
) {
    (void)auto_commit;
    if (!seq_ids || !anchor_toks || !draft_toks || !pos0s || !out_anchor_preds || !out_draft_preds || !out_accepted || n_seqs <= 0 || n_seqs > 8) {
        return -1;
    }
    int32_t toks[16]{};
    int32_t n_per[8]{};
    int32_t preds[16]{};
    for (int i = 0; i < n_seqs; ++i) {
        toks[2 * i] = anchor_toks[i];
        toks[2 * i + 1] = draft_toks[i];
        n_per[i] = 2;
    }
    int rc = rad_tt_muse_step_decode_batch_spec(handle, seq_ids, toks, pos0s, n_per, n_seqs, preds);
    if (rc != 0) return rc;
    for (int i = 0; i < n_seqs; ++i) {
        out_anchor_preds[i] = preds[2 * i];
        out_draft_preds[i] = preds[2 * i + 1];
        out_accepted[i] = (out_anchor_preds[i] == draft_toks[i]) ? 1 : 0;
    }
    return 0;
}

int rad_tt_muse_commit_batch_pair(int64_t handle, const int32_t* seq_ids, const int32_t* acc_lens, int n_seqs) {
    return rad_tt_muse_commit_batch_spec(handle, seq_ids, acc_lens, n_seqs);
}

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
) {
    auto* eng = muse_find(handle);
    if (!eng || !tok_ids || !parents || !depths || !anc_masks || !out_preds || b <= 0 || b > 32 || seq_id < 0 || seq_id >= static_cast<int>(MUSE_MAX_SEQS)) return -1;
    try {
        MuseOpGuard og(eng->dev_id);
        std::lock_guard<std::mutex> elk(eng->exec_mtx);
        eng->init_seq_state(seq_id);
        eng->ensure_global_kv_slabs(seq_id, static_cast<uint32_t>(pos0 + b + 64));

        MuseCtrlHeader hdr{};
        hdr.m_tokens = static_cast<uint32_t>(b);
        hdr.pos0 = static_cast<uint32_t>(pos0);
        hdr.kv_len = static_cast<uint32_t>(pos0);
        hdr.is_tree = 1u;
        hdr.ctrl_flags = 0u;
        for (int i = 0; i < b; ++i) {
            hdr.tok_ids[i] = tok_ids[i];
            hdr.pos_ids[i] = pos0 + depths[i];
            hdr.parent[i] = parents[i];
            hdr.anc_mask[i] = anc_masks[i];
        }
        eng->write_ctrl(hdr);
        eng->write_embd_tokens(tok_ids, b, 1u);

        uint32_t bucket_b = (b <= 8) ? 8u : ((b <= 16) ? 16u : 32u);
        uint64_t key = (static_cast<uint64_t>(seq_id) << 32) | 0x10000ULL | bucket_b;
        auto it = eng->decode_cache.find(key);
        if (it == eng->decode_cache.end()) {
            it = eng->decode_cache.emplace(key, eng->build_decode_pack(seq_id, bucket_b, false)).first;
        }
        if (!eng->prof_dec_done && it->second.has_trace) {
            const char* pf = std::getenv("RAD_TT_MUSE_PROF");
            if (pf && pf[0] == '1') {
                eng->prof_dec_done = true;
                eng->execute_pack_prof(it->second, "decode", 1u);
            } else {
                eng->execute_pack(it->second, true);
            }
        } else {
            eng->execute_pack(it->second, true);
        }
        MuseLmHeadOut lm_out{};
        const bool rescore = eng->use_lm_rescore();
        eng->read_lm_out(lm_out, !rescore, false);
        if (rescore) {
            eng->rescore_lm_out(lm_out, static_cast<uint32_t>(b));
        }
        for (int i = 0; i < b && i < 32; ++i) {
            out_preds[i] = lm_out.pred_toks[i];
        }
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "rad-tt-muse: EXCEPTION in rad_tt_muse_verify_tree: %s\n", ex.what());
        return -1;
    }
}

int rad_tt_muse_commit_tree(int64_t handle, int seq_id, const int32_t* path, int n_acc, int pos0) {
    auto* eng = muse_find(handle);
    if (!eng || !path || n_acc <= 0 || n_acc > 32 || seq_id < 0 || seq_id >= static_cast<int>(MUSE_MAX_SEQS)) return -1;
    try {
        MuseOpGuard og(eng->dev_id);
        std::lock_guard<std::mutex> elk(eng->exec_mtx);
        eng->init_seq_state(seq_id);
        eng->ensure_global_kv_slabs(seq_id, static_cast<uint32_t>(pos0 + n_acc + 64));

        MuseCtrlHeader hdr{};
        hdr.m_tokens = static_cast<uint32_t>(n_acc);
        hdr.pos0 = static_cast<uint32_t>(pos0);
        for (int i = 0; i < n_acc; ++i) {
            hdr.parent[i] = path[i];
            if (path[i] >= 0 && path[i] < 32) {
                hdr.pos_ids[path[i]] = pos0 + i;
            }
        }
        eng->write_ctrl(hdr);

        uint64_t key = static_cast<uint64_t>(seq_id);
        auto it = eng->commit_cache.find(key);
        if (it == eng->commit_cache.end()) {
            it = eng->commit_cache.emplace(key, eng->build_commit_pack(seq_id)).first;
        }
        eng->execute_pack(it->second, true);
        int max_row = 0;
        for (int i = 0; i < n_acc; ++i) {
            if (path[i] > max_row) max_row = path[i];
        }
        uint32_t commit_tall = (max_row < 8) ? 8u : ((max_row < 16) ? 16u : 32u);
        eng->sync_ds_context(seq_id, pos0, n_acc, true, 1u, commit_tall);
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "rad-tt-muse: EXCEPTION in rad_tt_muse_commit_tree: %s\n", ex.what());
        return -1;
    }
}

int rad_tt_muse_dstreamer_draft(
    int64_t handle,
    int seq_id,
    int32_t anchor_tok,
    int pos0,
    int k_len,
    int32_t* out_draft_toks
) {
    auto* eng = muse_find(handle);
    if (!eng || !out_draft_toks || k_len <= 0 || k_len > 16 || !eng->has_dstreamer || seq_id < 0 || seq_id >= static_cast<int>(MUSE_MAX_SEQS)) return -1;
    try {
        MuseOpGuard og(eng->dev_id);
        std::lock_guard<std::mutex> elk(eng->exec_mtx);
        eng->init_seq_state(seq_id);

        MuseCtrlHeader hdr{};
        hdr.m_tokens = static_cast<uint32_t>(k_len);
        hdr.pos0 = static_cast<uint32_t>(pos0);
        hdr.kv_len = static_cast<uint32_t>(std::max(0, eng->seqs[seq_id].ds_kv_synced_pos));
        hdr.tok_ids[0] = anchor_tok;
        hdr.pos_ids[0] = pos0;
        for (int i = 1; i < k_len; ++i) {
            hdr.tok_ids[i] = eng->ds_mask_id;
            hdr.pos_ids[i] = pos0 + i;
        }
        eng->write_ctrl(hdr);
        eng->write_embd_tokens(hdr.tok_ids, k_len, 1u, true, eng->ds_x_buf);

        uint64_t key = (static_cast<uint64_t>(seq_id) << 32) | (static_cast<uint64_t>(k_len) << 1) | 1ULL;
        auto it = eng->ds_draft_cache.find(key);
        if (it == eng->ds_draft_cache.end()) {
            it = eng->ds_draft_cache.emplace(key, eng->build_ds_draft_pack(seq_id, static_cast<uint32_t>(k_len), true)).first;
        }
        eng->execute_pack(it->second, true);
        MuseLmHeadOut lm_out{};
        eng->read_lm_out(lm_out, true, false);
        bool use_map = eng->ds_lm_head.loaded && !eng->ds_lm_id_map.empty();
        auto map_tok = [&](int32_t raw_id) -> int32_t {
            if (use_map && raw_id >= 0 && static_cast<size_t>(raw_id) < eng->ds_lm_id_map.size()) {
                return eng->ds_lm_id_map[raw_id];
            }
            return (raw_id >= 0) ? raw_id : anchor_tok;
        };
        if (k_len == 1) {
            out_draft_toks[0] = map_tok(lm_out.pred_toks[0]);
        } else {
            out_draft_toks[0] = anchor_tok;
            for (int i = 1; i < k_len; ++i) {
                out_draft_toks[i] = map_tok(lm_out.pred_toks[i]);
            }
        }
        return k_len;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "rad-tt-muse: EXCEPTION in rad_tt_muse_dstreamer_draft: %s\n", ex.what());
        return -1;
    }
}

static int m_dstreamer_draft_tree_locked(
    MuseEngine* eng,
    int seq_id,
    int32_t anchor_tok,
    int pos0,
    int tree_b,
    int max_total,
    int32_t* out_toks,
    int32_t* out_parents,
    int32_t* out_depths,
    uint64_t* out_anc
) {
    eng->init_seq_state(seq_id);

    const int ds_k_cfg = std::clamp(eng->ds_k, 2, 16);
    const bool has_sel = eng->ds_sel_proj.loaded && eng->ds_h_proj_buf && !eng->ds_pred_cb.empty() && !eng->ds_succ_cb.empty() && eng->ds_rank > 0 && eng->ds_vocab > 0;
    const bool top1_only = !has_sel && (tree_b <= 1);

    MuseCtrlHeader hdr{};
    hdr.m_tokens = static_cast<uint32_t>(ds_k_cfg);
    hdr.pos0 = static_cast<uint32_t>(pos0);
    hdr.kv_len = static_cast<uint32_t>(std::max(0, eng->seqs[seq_id].ds_kv_synced_pos));
    hdr.tok_ids[0] = anchor_tok;
    hdr.pos_ids[0] = pos0;
    for (int i = 1; i < ds_k_cfg; ++i) {
        hdr.tok_ids[i] = eng->ds_mask_id;
        hdr.pos_ids[i] = pos0 + i;
    }
    eng->write_ctrl(hdr);
    eng->write_embd_tokens(hdr.tok_ids, ds_k_cfg, 1u, true, eng->ds_x_buf);

    uint64_t key = (static_cast<uint64_t>(seq_id) << 32) | (static_cast<uint64_t>(ds_k_cfg) << 1) | (top1_only ? 1ULL : 0ULL);
    auto it = eng->ds_draft_cache.find(key);
    if (it == eng->ds_draft_cache.end()) {
        it = eng->ds_draft_cache.emplace(key, eng->build_ds_draft_pack(seq_id, static_cast<uint32_t>(ds_k_cfg), top1_only)).first;
    }
    eng->execute_pack(it->second, true);

    MuseLmHeadOut lm_out{};
    eng->read_lm_out(lm_out, top1_only, false);

    bool use_map = eng->ds_lm_head.loaded && !eng->ds_lm_id_map.empty();
    auto map_tok = [&](int32_t raw_id) -> int32_t {
        if (use_map && raw_id >= 0 && static_cast<size_t>(raw_id) < eng->ds_lm_id_map.size()) {
            return eng->ds_lm_id_map[raw_id];
        }
        return (raw_id >= 0) ? raw_id : anchor_tok;
    };

    int cap = std::min(max_total, 32);
    out_toks[0] = anchor_tok;
    out_parents[0] = -1;
    out_depths[0] = 0;
    out_anc[0] = 1ULL;

    if (!has_sel) {
        int n = 1;
        int prev_main = 0;
        int branch = std::clamp(tree_b, 1, 4);
        for (int slot = 1; slot < ds_k_cfg && n < cap; ++slot) {
            int32_t t0 = map_tok(top1_only ? lm_out.pred_toks[slot] : lm_out.top16_ids[slot][0]);
            out_toks[n] = t0;
            out_parents[n] = prev_main;
            out_depths[n] = slot;
            out_anc[n] = out_anc[prev_main] | (1ULL << n);
            int cur_main = n++;
            if (slot == 1 && !top1_only && branch > 1) {
                for (int bi = 1; bi < branch && bi < 16 && n < cap; ++bi) {
                    int32_t tb = map_tok(lm_out.top16_ids[1][bi]);
                    if (tb == t0) continue;
                    out_toks[n] = tb;
                    out_parents[n] = 0;
                    out_depths[n] = 1;
                    out_anc[n] = 1ULL | (1ULL << n);
                    ++n;
                }
            }
            prev_main = cur_main;
        }
        return n;
    }

    auto& cq = eng->dev->mesh_command_queue(0);
    const int rank = eng->ds_rank;
    const uint32_t hp_nt = static_cast<uint32_t>((rank + 31) / 32);
    std::vector<uint32_t> hp_words(eng->ds_h_proj_buf->size() / 4u, 0u);
    distributed::EnqueueReadMeshBuffer(cq, hp_words, eng->ds_h_proj_buf, true);
    const uint16_t* hp_tiles = reinterpret_cast<const uint16_t*>(hp_words.data());
    std::vector<float> h_proj(static_cast<size_t>(ds_k_cfg) * static_cast<size_t>(rank), 0.0f);
    for (int slot = 1; slot < ds_k_cfg; ++slot) {
        float* row = h_proj.data() + static_cast<size_t>(slot) * static_cast<size_t>(rank);
        for (int r = 0; r < rank; ++r) {
            uint32_t rt = static_cast<uint32_t>(r) >> 5;
            uint32_t rc = static_cast<uint32_t>(r) & 31u;
            if (rt < hp_nt) {
                row[r] = m_bf16_to_f32(hp_tiles[static_cast<size_t>(rt) * 1024u + muse_tile_elem_off(static_cast<uint32_t>(slot), rc)]);
            }
        }
    }

    const int target_b = std::clamp(std::min(tree_b, cap), 1, 32);
    float node_lp[32]{};
    float pool_lp[32][16];
    int32_t pool_tok[32][16]{};
    for (int i = 0; i < 32; ++i) {
        for (int k = 0; k < 16; ++k) pool_lp[i][k] = -1e30f;
    }
    node_lp[0] = 0.0f;
    std::vector<float> cond(static_cast<size_t>(rank), 0.0f);

    int n_nodes = 1;
    for (int step = 0; step < target_b; ++step) {
        if (step > 0) {
            float best_lp = -1e30f;
            int best_u = -1;
            int best_c = -1;
            for (int u = 0; u < step; ++u) {
                if (out_depths[u] >= ds_k_cfg - 1) continue;
                for (int c = 0; c < 16; ++c) {
                    if (pool_lp[u][c] > best_lp) {
                        best_lp = pool_lp[u][c];
                        best_u = u;
                        best_c = c;
                    }
                }
            }
            if (best_u < 0 || best_lp <= -1e20f) break;
            pool_lp[best_u][best_c] = -1e30f;
            out_toks[step] = pool_tok[best_u][best_c];
            out_parents[step] = best_u;
            out_depths[step] = out_depths[best_u] + 1;
            out_anc[step] = out_anc[best_u] | (1ULL << step);
            node_lp[step] = best_lp;
            n_nodes = step + 1;
        }
        if (step == target_b - 1) break;
        int dep = out_depths[step];
        if (dep < ds_k_cfg - 1) {
            int slot = dep + 1;
            int pt = out_toks[step];
            if (pt < 0 || pt >= eng->ds_vocab) continue;
            const float* hp = h_proj.data() + static_cast<size_t>(slot) * static_cast<size_t>(rank);
            const uint16_t* pb = eng->ds_pred_cb.data() + static_cast<size_t>(pt) * static_cast<size_t>(rank);
            for (int r = 0; r < rank; ++r) {
                cond[r] = m_bf16_to_f32(pb[r]) * hp[r];
            }
            float scs[16];
            int32_t cids[16];
            float mx = -1e30f;
            for (int k = 0; k < 16; ++k) {
                int cid = map_tok(lm_out.top16_ids[slot][k]);
                cids[k] = cid;
                if (cid < 0 || cid >= eng->ds_vocab) {
                    scs[k] = -1e30f;
                    continue;
                }
                const uint16_t* sb = eng->ds_succ_cb.data() + static_cast<size_t>(cid) * static_cast<size_t>(rank);
                float dot = 0.0f;
                for (int r = 0; r < rank; ++r) {
                    dot += m_bf16_to_f32(sb[r]) * cond[r];
                }
                float sc = m_bf16_to_f32(lm_out.top16_vals_bf16[slot][k]) + dot;
                if (eng->ds_softcap > 0.0f) sc = eng->ds_softcap * std::tanh(sc / eng->ds_softcap);
                scs[k] = sc;
                if (sc > mx) mx = sc;
            }
            float se = 0.0f;
            for (int k = 0; k < 16; ++k) {
                if (scs[k] > -1e20f) se += std::exp(scs[k] - mx);
            }
            float lse = mx + std::log(std::max(se, 1e-30f));
            float base_lp = node_lp[step];
            for (int k = 0; k < 16; ++k) {
                if (cids[k] >= 0 && cids[k] < eng->ds_vocab && scs[k] > -1e20f) {
                    pool_lp[step][k] = base_lp + (scs[k] - lse);
                    pool_tok[step][k] = cids[k];
                }
            }
        }
    }
    int leaf_idx = 0;
    for (int i = 1; i < n_nodes; ++i) {
        if (out_depths[i] > out_depths[leaf_idx] || (out_depths[i] == out_depths[leaf_idx] && node_lp[i] > node_lp[leaf_idx])) {
            leaf_idx = i;
        }
    }
    while (n_nodes < cap && out_depths[leaf_idx] < ds_k_cfg - 1) {
        int slot = out_depths[leaf_idx] + 1;
        int pt = out_toks[leaf_idx];
        if (pt < 0 || pt >= eng->ds_vocab) break;
        const float* hp = h_proj.data() + static_cast<size_t>(slot) * static_cast<size_t>(rank);
        const uint16_t* pb = eng->ds_pred_cb.data() + static_cast<size_t>(pt) * static_cast<size_t>(rank);
        for (int r = 0; r < rank; ++r) {
            cond[r] = m_bf16_to_f32(pb[r]) * hp[r];
        }
        float best_sc = -1e30f;
        int32_t best_cid = -1;
        for (int k = 0; k < 16; ++k) {
            int cid = map_tok(lm_out.top16_ids[slot][k]);
            if (cid < 0 || cid >= eng->ds_vocab) continue;
            const uint16_t* sb = eng->ds_succ_cb.data() + static_cast<size_t>(cid) * static_cast<size_t>(rank);
            float dot = 0.0f;
            for (int r = 0; r < rank; ++r) {
                dot += m_bf16_to_f32(sb[r]) * cond[r];
            }
            float sc = m_bf16_to_f32(lm_out.top16_vals_bf16[slot][k]) + dot;
            if (eng->ds_softcap > 0.0f) sc = eng->ds_softcap * std::tanh(sc / eng->ds_softcap);
            if (sc > best_sc) {
                best_sc = sc;
                best_cid = cid;
            }
        }
        if (best_cid < 0) break;
        out_toks[n_nodes] = best_cid;
        out_parents[n_nodes] = leaf_idx;
        out_depths[n_nodes] = out_depths[leaf_idx] + 1;
        out_anc[n_nodes] = out_anc[leaf_idx] | (1ULL << n_nodes);
        leaf_idx = n_nodes++;
    }
    return n_nodes;
}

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
) {
    auto* eng = muse_find(handle);
    if (!eng || !out_toks || !out_parents || !out_depths || !out_anc || max_total <= 0 || !eng->has_dstreamer || seq_id < 0 || seq_id >= static_cast<int>(MUSE_MAX_SEQS)) return -1;
    try {
        MuseOpGuard og(eng->dev_id);
        std::lock_guard<std::mutex> elk(eng->exec_mtx);
        return m_dstreamer_draft_tree_locked(eng, seq_id, anchor_tok, pos0, tree_b, max_total, out_toks, out_parents, out_depths, out_anc);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "rad-tt-muse: EXCEPTION in rad_tt_muse_dstreamer_draft_tree: %s\n", ex.what());
        return -1;
    }
}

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
) {
    auto* eng = muse_find(handle);
    if (!eng || !path || n_acc <= 0 || n_acc > 32 || !out_toks || !out_parents || !out_depths || !out_anc || max_total <= 0 || !eng->has_dstreamer || seq_id < 0 || seq_id >= static_cast<int>(MUSE_MAX_SEQS)) return -1;
    try {
        MuseOpGuard og(eng->dev_id);
        std::lock_guard<std::mutex> elk(eng->exec_mtx);
        eng->init_seq_state(seq_id);
        eng->ensure_global_kv_slabs(seq_id, static_cast<uint32_t>(commit_pos0 + n_acc + 64));

        MuseCtrlHeader hdr{};
        hdr.m_tokens = static_cast<uint32_t>(n_acc);
        hdr.pos0 = static_cast<uint32_t>(commit_pos0);
        int max_row = 0;
        for (int i = 0; i < n_acc; ++i) {
            hdr.parent[i] = path[i];
            if (path[i] >= 0 && path[i] < 32) {
                hdr.pos_ids[path[i]] = commit_pos0 + i;
                if (path[i] > max_row) max_row = path[i];
            }
        }
        eng->write_ctrl(hdr);

        uint64_t ckey = static_cast<uint64_t>(seq_id);
        auto cit = eng->commit_cache.find(ckey);
        if (cit == eng->commit_cache.end()) {
            cit = eng->commit_cache.emplace(ckey, eng->build_commit_pack(seq_id)).first;
        }
        eng->execute_pack(cit->second, true);
        uint32_t commit_tall = (max_row < 8) ? 8u : ((max_row < 16) ? 16u : 32u);
        eng->sync_ds_context(seq_id, commit_pos0, n_acc, true, 1u, commit_tall);

        return m_dstreamer_draft_tree_locked(eng, seq_id, anchor_tok, draft_pos0, tree_b, max_total, out_toks, out_parents, out_depths, out_anc);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "rad-tt-muse: EXCEPTION in rad_tt_muse_commit_and_draft_tree: %s\n", ex.what());
        return -1;
    }
}

int rad_tt_muse_dstreamer_draft_multi_k(
    int64_t handle,
    const int32_t* seq_ids,
    const int32_t* anchor_toks,
    const int32_t* pos0s,
    const int32_t* k_lens,
    int n_seqs,
    int32_t* out_chains
) {
    auto* eng = muse_find(handle);
    if (!eng || !seq_ids || !anchor_toks || !pos0s || !k_lens || !out_chains || n_seqs <= 0 || n_seqs > 8 || !eng->has_dstreamer) return -1;
    int max_k = 1;
    for (int i = 0; i < n_seqs; ++i) {
        int ku = std::clamp(k_lens[i], 1, 4);
        if (ku > max_k) max_k = ku;
    }
    if (max_k <= 1) {
        for (int i = 0; i < n_seqs * 3; ++i) out_chains[i] = anchor_toks[i / 3];
        return n_seqs;
    }
    try {
        MuseOpGuard og(eng->dev_id);
        std::lock_guard<std::mutex> elk(eng->exec_mtx);
        const int b_total = n_seqs * max_k;
        MuseCtrlHeader hdr{};
        hdr.m_tokens = static_cast<uint32_t>(b_total);
        hdr.is_tree = 1u;
        hdr.ctrl_flags = MUSE_CTRL_FLAG_MULTI_SEQ;
        for (int u = 0; u < n_seqs; ++u) {
            int sid = seq_ids[u];
            if (sid < 0 || sid >= static_cast<int>(MUSE_MAX_SEQS)) return -1;
            eng->init_seq_state(sid);
            int p0 = std::max(0, pos0s[u]);
            uint32_t rlen = static_cast<uint32_t>(std::max(0, eng->seqs[sid].ds_kv_synced_pos));
            int r0 = u * max_k;
            for (int j = 0; j < max_k; ++j) {
                int row = r0 + j;
                hdr.tok_ids[row] = (j == 0) ? anchor_toks[u] : eng->ds_mask_id;
                hdr.pos_ids[row] = p0 + j;
                hdr.row_seq[row] = static_cast<uint32_t>(sid);
                hdr.row_kv_len[row] = rlen;
                hdr.anc_mask[row] = (eng->ds_causal_block != 0u)
                    ? ((((1ULL << (j + 1)) - 1ULL)) << r0)
                    : ((((1ULL << max_k) - 1ULL)) << r0);
            }
        }
        eng->write_ctrl(hdr);
        eng->write_embd_tokens(hdr.tok_ids, b_total, 1u, true, eng->ds_x_buf);

        const uint32_t tall = (b_total <= 16) ? 16u : 32u;
        uint64_t key = (static_cast<uint64_t>(max_k) << 8) | static_cast<uint64_t>(tall);
        auto it = eng->ds_draft_multi_cache.find(key);
        if (it == eng->ds_draft_multi_cache.end()) {
            it = eng->ds_draft_multi_cache.emplace(key, eng->build_ds_draft_multi_pack(static_cast<uint32_t>(max_k), tall)).first;
        }
        eng->execute_pack(it->second, true);

        MuseLmHeadOut lm_out{};
        eng->read_lm_out(lm_out, true, false);
        bool use_map = eng->ds_lm_head.loaded && !eng->ds_lm_id_map.empty();
        auto map_tok = [&](int32_t raw_id, int32_t fallback) -> int32_t {
            if (use_map && raw_id >= 0 && static_cast<size_t>(raw_id) < eng->ds_lm_id_map.size()) {
                return eng->ds_lm_id_map[raw_id];
            }
            return (raw_id >= 0) ? raw_id : fallback;
        };
        for (int u = 0; u < n_seqs; ++u) {
            int r0 = u * max_k;
            for (int s = 0; s < 3; ++s) {
                if (s + 1 < max_k) {
                    out_chains[u * 3 + s] = map_tok(lm_out.pred_toks[r0 + 1 + s], anchor_toks[u]);
                } else {
                    out_chains[u * 3 + s] = anchor_toks[u];
                }
            }
        }
        return n_seqs;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "rad-tt-muse: EXCEPTION in rad_tt_muse_dstreamer_draft_multi_k: %s\n", ex.what());
        return -1;
    }
}

int rad_tt_muse_dstreamer_draft_multi(
    int64_t handle,
    const int32_t* seq_ids,
    const int32_t* anchor_toks,
    const int32_t* pos0s,
    int n_seqs,
    int32_t* out_draft_toks
) {
    if (!seq_ids || !anchor_toks || !pos0s || !out_draft_toks || n_seqs <= 0 || n_seqs > 16) return -1;
    if (n_seqs <= 8) {
        int32_t k_lens[8];
        int32_t chains[24]{};
        for (int i = 0; i < n_seqs; ++i) k_lens[i] = 2;
        int rc = rad_tt_muse_dstreamer_draft_multi_k(handle, seq_ids, anchor_toks, pos0s, k_lens, n_seqs, chains);
        if (rc >= 0) {
            for (int i = 0; i < n_seqs; ++i) out_draft_toks[i] = chains[i * 3];
            return n_seqs;
        }
    }
    for (int i = 0; i < n_seqs; ++i) {
        int32_t tmp[2] = {anchor_toks[i], anchor_toks[i]};
        int rc = rad_tt_muse_dstreamer_draft(handle, seq_ids[i], anchor_toks[i], pos0s[i], 2, tmp);
        if (rc < 0) return rc;
        out_draft_toks[i] = tmp[1];
    }
    return n_seqs;
}

}

#else

extern "C" {
int64_t rad_tt_muse_create(int, int, int, int, int, int, int, int, int, int, float, float, float, float, float, float, const uint8_t*, const uint8_t*) { return -1; }
int rad_tt_muse_destroy(int64_t) { return -1; }
int rad_tt_muse_upload_tok_embd(int64_t, const uint16_t*, int, int) { return -1; }
int rad_tt_muse_upload_dense(int64_t, int, int, const float*, const uint16_t*, int, int, int, int) { return -1; }
int rad_tt_muse_upload_vec(int64_t, int, int, const float*, int) { return -1; }
int rad_tt_muse_upload_ds_selector(int64_t, const uint16_t*, const uint16_t*, int, int, float) { return -1; }
int rad_tt_muse_upload_ds_lm_head(int64_t, const uint16_t*, const int32_t*, int, int, int) { return -1; }
int rad_tt_muse_finalize(int64_t, int, int, const int*, int, int, int, int) { return -1; }
int rad_tt_muse_set_ds_causal(int64_t, int) { return -1; }
int rad_tt_muse_set_kv_tq_bits(int64_t, int) { return -1; }
int rad_tt_muse_reset_seq(int64_t, int) { return -1; }
int rad_tt_muse_prefill(int64_t, int, const int32_t*, int, int, int32_t*) { return -1; }
int rad_tt_muse_step_decode(int64_t, int, int32_t, int, int32_t*) { return -1; }
int rad_tt_muse_step_decode_batch(int64_t, const int32_t*, const int32_t*, const int32_t*, int, int32_t*) { return -1; }
int rad_tt_muse_step_decode_batch_pair(int64_t, const int32_t*, const int32_t*, const int32_t*, const int32_t*, int, int, int32_t*, int32_t*, int32_t*) { return -1; }
int rad_tt_muse_commit_batch_pair(int64_t, const int32_t*, const int32_t*, int) { return -1; }
int rad_tt_muse_commit_batch_spec(int64_t, const int32_t*, const int32_t*, int) { return -1; }
int rad_tt_muse_step_decode_batch_spec(int64_t, const int32_t*, const int32_t*, const int32_t*, const int32_t*, int, int32_t*) { return -1; }
int rad_tt_muse_verify_tree(int64_t, int, const int32_t*, const int32_t*, const int32_t*, const uint64_t*, int, int, int32_t*) { return -1; }
int rad_tt_muse_commit_tree(int64_t, int, const int32_t*, int, int) { return -1; }
int rad_tt_muse_dstreamer_draft(int64_t, int, int32_t, int, int, int32_t*) { return -1; }
int rad_tt_muse_dstreamer_draft_tree(int64_t, int, int32_t, int, int, int, int32_t*, int32_t*, int32_t*, uint64_t*) { return -1; }
int rad_tt_muse_dstreamer_draft_multi(int64_t, const int32_t*, const int32_t*, const int32_t*, int, int32_t*) { return -1; }
int rad_tt_muse_dstreamer_draft_multi_k(int64_t, const int32_t*, const int32_t*, const int32_t*, const int32_t*, int, int32_t*) { return -1; }
int rad_tt_muse_commit_and_draft_tree(int64_t, int, const int32_t*, int, int, int32_t, int, int, int, int32_t*, int32_t*, int32_t*, uint64_t*) { return -1; }
}

#endif
