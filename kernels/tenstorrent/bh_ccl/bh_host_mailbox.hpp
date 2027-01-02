#pragma once
#include <cstdint>

#define RAD_TT_MAILBOX_MAGIC 0x52414454544D4231ULL
#define RAD_TT_MAILBOX_VERSION 1u
#define RAD_TT_MAILBOX_MAX_BATCH 64u
#define RAD_TT_MAILBOX_TOP_K 16u
#define RAD_TT_MAILBOX_BYTES 4096u

enum RadTtMailboxOp : uint32_t {
    RAD_TT_MB_OP_NOP = 0u,
    RAD_TT_MB_OP_DECODE = 1u,
    RAD_TT_MB_OP_DECODE_BATCH = 2u,
    RAD_TT_MB_OP_VERIFY_TREE = 3u,
    RAD_TT_MB_OP_PREFILL_CHUNK = 4u,
    RAD_TT_MB_OP_TOP16_MERGE = 5u,
    RAD_TT_MB_OP_SHUTDOWN = 0xFFFFFFFFu
};

struct alignas(64) RadTtMailbox {
    volatile uint64_t req_seq;
    volatile uint32_t op_kind;
    volatile uint32_t batch_size;
    volatile uint32_t tp_rank;
    volatile uint32_t active_lanes;
    volatile uint32_t flags;
    volatile uint32_t kv_pos_base;
    uint64_t pad_req[4];

    volatile uint64_t done_seq;
    volatile uint32_t status;
    volatile uint32_t fault;
    volatile uint64_t device_cycles;
    uint64_t pad_done[5];

    int32_t tok_ids[64];
    int32_t pos_ids[64];
    int32_t pred_toks[64];
    uint32_t aux_args[64];

    int32_t top16_ids[16];
    float top16_vals[16];
    int32_t top16_peer_ids[16];
    float top16_peer_vals[16];

    uint8_t ple_inline[2560];

    uint64_t host_dma_addr;
    uint64_t magic;
    uint32_t version;
    uint32_t dev_id;
    uint32_t pinned;
    uint32_t pad_tail[25];
};

static_assert(sizeof(RadTtMailbox) == RAD_TT_MAILBOX_BYTES, "RadTtMailbox must be exactly 4096 bytes");

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
#include "api/dataflow/dataflow_api.h"
#include "internal/firmware_common.h"

namespace bh_mailbox {

constexpr uint32_t PCIE_DOOR = NOC_XY_ENCODING(PCIE_NOC_X, PCIE_NOC_Y);
constexpr uint32_t MAIL_VC = 3u;
constexpr uint32_t MAX_BURST = 8192u;

inline void read_from_host(uint64_t host_dma_addr, uint32_t dst_l1, uint32_t nbytes) {
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {}
    NOC_CMD_BUF_WRITE_REG(
        noc_index,
        read_cmd_buf,
        NOC_CTRL,
        NOC_CMD_CPY | NOC_CMD_RD | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(MAIL_VC)
    );
    uint32_t off = 0u;
    while (off < nbytes) {
        const uint32_t rem = nbytes - off;
        const uint32_t burst = (rem < MAX_BURST) ? rem : MAX_BURST;
        noc_read_with_state<noc_mode, read_cmd_buf, CQ_NOC_SNDL, CQ_NOC_SEND, CQ_NOC_WAIT>(
            noc_index, PCIE_DOOR, host_dma_addr + off, dst_l1 + off, burst
        );
        off += burst;
    }
    noc_async_read_barrier();
    noc_async_read_clear_pcie_state(noc_index, read_cmd_buf);
    noc_async_read_set_trid(0);
}

inline void write_to_host(uint32_t src_l1, uint64_t host_dma_addr, uint32_t nbytes) {
    while (!noc_cmd_buf_ready(noc_index, write_cmd_buf)) {}
    noc_write_init_state<write_cmd_buf>(noc_index, MAIL_VC);
    uint32_t off = 0u;
    while (off < nbytes) {
        const uint32_t rem = nbytes - off;
        const uint32_t burst = (rem < MAX_BURST) ? rem : MAX_BURST;
        noc_wwrite_with_state<noc_mode, write_cmd_buf, CQ_NOC_SNDL, CQ_NOC_SEND, CQ_NOC_WAIT>(
            noc_index, src_l1 + off, PCIE_DOOR, host_dma_addr + off, burst
        );
        off += burst;
    }
    noc_async_write_barrier();
    noc_async_write_clear_pcie_state(noc_index, write_cmd_buf);
    noc_async_write_set_trid(0);
}

inline uint64_t poll_host_req(uint64_t host_dma_addr, uint32_t l1_mb_addr, uint64_t last_seq) {
    for (;;) {
        read_from_host(host_dma_addr, l1_mb_addr, 64u);
        invalidate_l1_cache();
        const auto* mb = reinterpret_cast<const volatile tt_l1_ptr RadTtMailbox*>(l1_mb_addr);
        const uint64_t seq = mb->req_seq;
        if (seq > last_seq) {
            read_from_host(host_dma_addr + 64u, l1_mb_addr + 64u, 1344u);
            invalidate_l1_cache();
            return seq;
        }
    }
}

inline void publish_done(uint64_t host_dma_addr, uint32_t l1_mb_addr, uint64_t seq, uint32_t status_code) {
    auto* mb = reinterpret_cast<volatile tt_l1_ptr RadTtMailbox*>(l1_mb_addr);
    mb->status = status_code;
    mb->done_seq = seq;
    write_to_host(l1_mb_addr + 640u, host_dma_addr + 640u, 768u);
    write_to_host(l1_mb_addr + 64u, host_dma_addr + 64u, 64u);
}

}

#elif !defined(COMPILE_FOR_TRISC)
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifndef _WIN32
#include <fcntl.h>
#include <linux/types.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace bh_mailbox {

#ifndef _WIN32
#define RAD_TT_IOCTL_PIN_PAGES _IO(0xFA, 7)
#define RAD_TT_IOCTL_UNPIN_PAGES _IO(0xFA, 13)
#define RAD_TT_PIN_PAGES_CONTIGUOUS 1u
#define RAD_TT_PIN_PAGES_NOC_DMA 2u

struct rad_tt_pin_pages_in {
    __u32 output_size_bytes;
    __u32 flags;
    __u64 virtual_address;
    __u64 size;
};

struct rad_tt_pin_pages_out {
    __u64 physical_address;
};

struct rad_tt_pin_pages {
    rad_tt_pin_pages_in in;
    rad_tt_pin_pages_out out;
};

struct rad_tt_unpin_pages_in {
    __u64 virtual_address;
    __u64 size;
    __u64 reserved0;
    __u64 reserved1;
};

struct rad_tt_unpin_pages {
    rad_tt_unpin_pages_in in;
};
#endif

static inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

class PinnedHostMailbox {
    RadTtMailbox* mb_ = nullptr;
    uint64_t dma_addr_ = 0ULL;
    int dev_fd_ = -1;
    int dev_id_ = 0;
    bool mmap_owned_ = false;
    bool pinned_ = false;

public:
    PinnedHostMailbox() = default;
    PinnedHostMailbox(const PinnedHostMailbox&) = delete;
    PinnedHostMailbox& operator=(const PinnedHostMailbox&) = delete;

    ~PinnedHostMailbox() {
        close();
    }

    bool init(int dev_id) {
        close();
        dev_id_ = dev_id;
#ifndef _WIN32
        void* mem = mmap(nullptr, RAD_TT_MAILBOX_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED) {
            return false;
        }
        mmap_owned_ = true;
        mb_ = reinterpret_cast<RadTtMailbox*>(mem);
        std::memset(mb_, 0, RAD_TT_MAILBOX_BYTES);

        char dev_path[64];
        std::snprintf(dev_path, sizeof(dev_path), "/dev/tenstorrent/%d", dev_id);
        dev_fd_ = ::open(dev_path, O_RDWR | O_CLOEXEC);
        if (dev_fd_ >= 0) {
            rad_tt_pin_pages pin{};
            pin.in.output_size_bytes = sizeof(rad_tt_pin_pages_out);
            pin.in.flags = RAD_TT_PIN_PAGES_CONTIGUOUS | RAD_TT_PIN_PAGES_NOC_DMA;
            pin.in.virtual_address = reinterpret_cast<uint64_t>(mem);
            pin.in.size = RAD_TT_MAILBOX_BYTES;
            if (ioctl(dev_fd_, RAD_TT_IOCTL_PIN_PAGES, &pin) == 0 && pin.out.physical_address != 0ULL) {
                dma_addr_ = pin.out.physical_address;
                pinned_ = true;
            } else {
                pin.in.flags = RAD_TT_PIN_PAGES_NOC_DMA;
                pin.out.physical_address = 0ULL;
                if (ioctl(dev_fd_, RAD_TT_IOCTL_PIN_PAGES, &pin) == 0 && pin.out.physical_address != 0ULL) {
                    dma_addr_ = pin.out.physical_address;
                    pinned_ = true;
                }
            }
        }
#else
        mb_ = static_cast<RadTtMailbox*>(::operator new(RAD_TT_MAILBOX_BYTES, std::align_val_t(64)));
        if (!mb_) return false;
        std::memset(mb_, 0, RAD_TT_MAILBOX_BYTES);
#endif
        mb_->host_dma_addr = dma_addr_;
        mb_->magic = RAD_TT_MAILBOX_MAGIC;
        mb_->version = RAD_TT_MAILBOX_VERSION;
        mb_->dev_id = static_cast<uint32_t>(dev_id);
        mb_->pinned = pinned_ ? 1u : 0u;
        return true;
    }

    void close() {
#ifndef _WIN32
        if (pinned_ && dev_fd_ >= 0 && mb_) {
            rad_tt_unpin_pages unpin{};
            unpin.in.virtual_address = reinterpret_cast<uint64_t>(mb_);
            unpin.in.size = RAD_TT_MAILBOX_BYTES;
            (void)ioctl(dev_fd_, RAD_TT_IOCTL_UNPIN_PAGES, &unpin);
        }
        if (dev_fd_ >= 0) {
            ::close(dev_fd_);
            dev_fd_ = -1;
        }
        if (mmap_owned_ && mb_) {
            munmap(mb_, RAD_TT_MAILBOX_BYTES);
        }
#else
        if (mb_) {
            ::operator delete(mb_, std::align_val_t(64));
        }
#endif
        mb_ = nullptr;
        dma_addr_ = 0ULL;
        mmap_owned_ = false;
        pinned_ = false;
    }

    RadTtMailbox* ptr() { return mb_; }
    const RadTtMailbox* ptr() const { return mb_; }
    uint64_t dma_addr() const { return dma_addr_; }
    bool is_pinned() const { return pinned_; }
    int dev_id() const { return dev_id_; }

    uint64_t submit(uint32_t op_kind, int batch_size, const int32_t* tok_ids, const int32_t* pos_ids) {
        if (!mb_) return 0ULL;
        int b = (batch_size < 0) ? 0 : ((batch_size > static_cast<int>(RAD_TT_MAILBOX_MAX_BATCH)) ? static_cast<int>(RAD_TT_MAILBOX_MAX_BATCH) : batch_size);
        mb_->op_kind = op_kind;
        mb_->batch_size = static_cast<uint32_t>(b);
        for (int i = 0; i < b; ++i) {
            mb_->tok_ids[i] = tok_ids ? tok_ids[i] : 0;
            mb_->pos_ids[i] = pos_ids ? pos_ids[i] : 0;
        }
        const uint64_t next_seq = mb_->req_seq + 1ULL;
        std::atomic_thread_fence(std::memory_order_release);
        mb_->req_seq = next_seq;
        return next_seq;
    }

    bool poll_done(uint64_t seq, uint64_t timeout_us) const {
        if (!mb_) return false;
        auto t0 = std::chrono::steady_clock::now();
        uint32_t spins = 0u;
        for (;;) {
            const uint64_t done = mb_->done_seq;
            std::atomic_thread_fence(std::memory_order_acquire);
            if (done >= seq) {
                return mb_->fault == 0u;
            }
            if (mb_->fault != 0u) {
                return false;
            }
            cpu_relax();
            if ((++spins & 1023u) == 0u) {
                auto elapsed = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - t0
                    ).count()
                );
                if (elapsed >= timeout_us) {
                    return false;
                }
            }
        }
    }
};

}
#endif
