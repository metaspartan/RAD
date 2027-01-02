#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

constexpr uint32_t MWS_NUM_BANKS = 8u;

FORCE_INLINE void mws_fence_word(uint32_t addr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
    asm volatile("addi zero, %0, 0" :: "r"(v) : "memory");
}

FORCE_INLINE void mws_mcast_write_trid(
    uint32_t src,
    uint64_t dst,
    uint32_t bytes,
    uint32_t dests,
    uint32_t trid
) {
    ncrisc_noc_fast_write_any_len<noc_mode, true>(
        noc_index,
        write_cmd_buf,
        src,
        dst,
        bytes,
        NOC_MULTICAST_WRITE_VC,
        true,
        false,
        dests,
        false,
        false,
        trid
    );
}

FORCE_INLINE void mws_mcast_flag_trid(
    uint32_t src,
    uint64_t dst,
    uint32_t dests,
    uint32_t trid
) {
    ncrisc_noc_fast_write_any_len<noc_mode, true>(
        noc_index,
        write_reg_cmd_buf,
        src,
        dst,
        4u,
        NOC_MULTICAST_WRITE_VC,
        true,
        false,
        dests,
        false,
        false,
        trid
    );
}

struct MwsRootReads {
    static constexpr uint32_t apart = (write_cmd_buf ^ read_cmd_buf) << NOC_CMD_BUF_OFFSET_BIT;
    static constexpr uint32_t word_idx(uint32_t reg) { return (reg - NOC_TARG_ADDR_LO) >> 2; }
    NocCmdBufState kept;
    uint32_t next_ptr;
    uint32_t issued;

    MwsRootReads()
        : next_ptr((read_cmd_buf << NOC_CMD_BUF_OFFSET_BIT) + (noc_index << NOC_INSTANCE_OFFSET_BIT) + NOC_TARG_ADDR_LO),
          issued(0u) {
        noc_cmd_buf_save_state(noc_index, write_cmd_buf, &kept);
        NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_RET_ADDR_MID, 0u);
        NOC_CMD_BUF_WRITE_REG(
            noc_index,
            write_cmd_buf,
            NOC_RET_ADDR_COORDINATE,
            NOC_CMD_BUF_READ_REG(noc_index, read_cmd_buf, NOC_RET_ADDR_COORDINATE));
    }

    FORCE_INLINE void end() {
        noc_cmd_buf_restore_state(noc_index, write_cmd_buf, &kept);
        noc_async_read_set_trid(0u);
    }

    FORCE_INLINE void begin(uint32_t id) {
        ncrisc_noc_set_transaction_id(noc_index, read_cmd_buf, id);
        ncrisc_noc_set_transaction_id(noc_index, write_cmd_buf, id);
    }

    FORCE_INLINE void bank(uint64_t door, uint32_t bytes) {
        ncrisc_noc_read_set_state<noc_mode, true, true>(noc_index, read_cmd_buf, door, bytes, 3u);
        ncrisc_noc_read_set_state<noc_mode, true, true>(noc_index, write_cmd_buf, door, bytes, 3u);
    }

    FORCE_INLINE void tile(uint32_t from_lo, uint32_t to_l1) {
        volatile uint32_t* r = reinterpret_cast<volatile uint32_t*>(next_ptr);
        while (r[word_idx(NOC_CMD_CTRL)]) {}
        r[word_idx(NOC_RET_ADDR_LO)] = to_l1;
        r[word_idx(NOC_TARG_ADDR_LO)] = from_lo;
        r[word_idx(NOC_CMD_CTRL)] = NOC_CTRL_SEND_REQ;
        next_ptr ^= apart;
        ++issued;
    }

    FORCE_INLINE void sent() {
        noc_reads_num_issued[noc_index] += issued;
        issued = 0u;
    }

    FORCE_INLINE bool came(uint32_t id) const {
        return noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
               noc_cmd_buf_ready(noc_index, write_cmd_buf) &&
               ncrisc_noc_read_with_transaction_id_flushed(noc_index, id);
    }
};

}

void kernel_main() {
    constexpr uint32_t is_read = get_compile_time_arg_val(0);
    constexpr uint32_t kt = get_compile_time_arg_val(1);
    constexpr uint32_t block = get_compile_time_arg_val(2);
    constexpr uint32_t rows = get_compile_time_arg_val(3);
    constexpr uint32_t turns = get_compile_time_arg_val(4);
    constexpr uint32_t passes = get_compile_time_arg_val(5);
    constexpr uint32_t slots = get_compile_time_arg_val(6);
    constexpr uint32_t stage = get_compile_time_arg_val(7);
    constexpr uint32_t joined = get_compile_time_arg_val(8);
    constexpr uint32_t mt = get_compile_time_arg_val(9);
    constexpr uint32_t others = get_compile_time_arg_val(10);
    constexpr uint32_t workers = get_compile_time_arg_val(11);
    constexpr uint32_t a_tb = get_compile_time_arg_val(12);
    constexpr uint32_t strips = get_compile_time_arg_val(13);

    constexpr uint32_t blocks = kt / block;
    constexpr uint32_t piece = rows * block;
    constexpr uint32_t pieces = passes * turns * blocks;
    constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_read = tt::CBIndex::c_2;

    if (pieces == 0u || mt == 0u) {
        return;
    }

    if constexpr (is_read != 0u) {
        const uint32_t a_addr = get_arg_val<uint32_t>(0);
        const uint32_t row_start = get_arg_val<uint32_t>(1);
        constexpr uint32_t blocks_per_strip = blocks / strips;
        constexpr uint32_t k_per_strip = kt / strips;
        constexpr uint32_t run = joined * block;
        constexpr uint32_t run_tiles = rows * run;
        constexpr uint32_t runs = pieces / joined;
        constexpr uint32_t ahead = stage - 1u;
        constexpr uint32_t across = blocks_per_strip / joined;
        const uint32_t base = get_write_ptr(cb_read);

        uint64_t door[MWS_NUM_BANKS];
        for (uint32_t b = 0u; b < MWS_NUM_BANKS; ++b) {
            door[b] = get_noc_addr_from_bank_id<true>(b, 0u);
        }

        MwsRootReads reads;

        auto ask = [&](uint32_t n) {
            const uint32_t turn = (n / across) % turns;
            const uint32_t strip = (strips > 1u) ? ((n / (across * turns)) % strips) : 0u;
            const uint32_t top = row_start + turn * rows;
            const uint32_t from_k = strip * k_per_strip + (n % across) * run;
            const uint32_t to = base + (n % stage) * run_tiles * a_tb;
            const uint32_t trid = 1u + (n % 12u);
            reads.begin(trid);
            for (uint32_t b = 0u; b < MWS_NUM_BANKS; ++b) {
                reads.bank(door[b], a_tb);
                const uint32_t bank_lo = static_cast<uint32_t>(door[b]) + a_addr;
                for (uint32_t j = 0u; j < joined; ++j) {
                    const uint32_t piece_dst = to + j * piece * a_tb;
                    const uint32_t piece_k = from_k + j * block;
                    for (uint32_t r = 0u; r < rows; ++r) {
                        const uint32_t row = (top + r < mt) ? (top + r) : (mt - 1u);
                        const uint32_t page = row * kt + piece_k;
                        const uint32_t lack = (b - page) & 7u;
                        uint32_t from_lo = bank_lo + ((page + lack) >> 3) * a_tb;
                        uint32_t dst_l1 = piece_dst + (r * block + lack) * a_tb;
                        for (uint32_t k = lack; k < block; k += MWS_NUM_BANKS, from_lo += a_tb, dst_l1 += MWS_NUM_BANKS * a_tb) {
                            reads.tile(from_lo, dst_l1);
                        }
                    }
                }
            }
            reads.sent();
        };

        for (uint32_t asked = 0u, came = 0u; came < runs;) {
            if (asked < runs && (asked - came) < ahead &&
                cb_pages_reservable_at_back(cb_read, (asked - came + 1u) * run_tiles)) {
                ask(asked++);
            }
            if (came < asked && reads.came(1u + (came % 12u))) {
                cb_push_back(cb_read, run_tiles);
                ++came;
            }
        }

        noc_async_read_barrier();
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf) || !noc_cmd_buf_ready(noc_index, write_cmd_buf)) {}
        reads.end();
        return;
    }

    const uint32_t mx0 = get_arg_val<uint32_t>(2);
    const uint32_t my0 = get_arg_val<uint32_t>(3);
    const uint32_t mx1 = get_arg_val<uint32_t>(4);
    const uint32_t my1 = get_arg_val<uint32_t>(5);
    const uint32_t sem_there_id = get_arg_val<uint32_t>(6);

    uint32_t sem_free_addr[8];
    volatile tt_l1_ptr uint32_t* sem_free_ptr[8];
    for (uint32_t s = 0u; s < slots; ++s) {
        sem_free_addr[s] = get_semaphore(get_arg_val<uint32_t>(7u + s));
        sem_free_ptr[s] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_free_addr[s]);
    }

    const uint32_t there_addr = get_semaphore(sem_there_id);
    volatile tt_l1_ptr uint32_t* there_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(there_addr);
    const uint32_t from = get_read_ptr(cb_read);
    const uint64_t room = get_noc_multicast_addr(mx0, my0, mx1, my1, get_write_ptr(cb_x));
    const uint64_t flag = get_noc_multicast_addr(mx0, my0, mx1, my1, there_addr);

    constexpr uint32_t size = piece * a_tb;
    constexpr uint32_t most = (8192u / a_tb) * a_tb;
    constexpr uint32_t packets = (size + most - 1u) / most;
    constexpr uint32_t numbers = 14u;
    constexpr uint32_t of_flags = 15u;
    constexpr uint32_t read_slots = stage * joined;

    uint32_t full[16] = {};
    reset_noc_trid_barrier_counter();

    auto answered_data = [&](uint32_t num) -> bool {
        return noc_cmd_buf_ready(noc_index, write_cmd_buf) &&
               ((NOC_STATUS_READ_REG(noc_index, NIU_MST_REQS_OUTSTANDING_ID(num)) & 255u) == full[num]);
    };
    auto answered_flag = [&]() -> bool {
        return noc_cmd_buf_ready(noc_index, write_reg_cmd_buf) &&
               ((NOC_STATUS_READ_REG(noc_index, NIU_MST_REQS_OUTSTANDING_ID(of_flags)) & 255u) == full[of_flags]);
    };

    uint32_t n = 0u;
    uint32_t k = 0u;
    uint32_t sent = 0u;
    uint32_t landed = 0u;
    uint32_t told = 0u;

    while (told < pieces) {
        invalidate_l1_cache();
        if (n < pieces && (sent - landed) < numbers && noc_cmd_buf_ready(noc_index, write_cmd_buf) &&
            (k != 0u || (cb_pages_available_at_front(cb_read, (n - told + 1u) * piece) &&
                         static_cast<int32_t>(*sem_free_ptr[n % slots] - (n / slots) * workers) >= 0))) {
            const uint32_t num = 1u + (sent % numbers);
            const uint32_t at = k * most;
            const uint32_t chunk = (k + 1u == packets) ? (size - at) : most;
            mws_mcast_write_trid(
                from + (n % read_slots) * size + at,
                room + (n % slots) * size + at,
                chunk,
                others,
                num
            );
            full[num] = (full[num] + 1u - others) & 255u;
            ++sent;
            if (++k == packets) {
                k = 0u;
                ++n;
            }
        }
        while (landed < sent && answered_data(1u + (landed % numbers))) {
            ++landed;
        }
        const uint32_t whole = landed / packets;
        if (whole != told && answered_flag()) {
            *there_ptr = whole;
            mws_fence_word(there_addr);
            mws_mcast_flag_trid(there_addr, flag, others, of_flags);
            full[of_flags] = (full[of_flags] + 1u - others) & 255u;
            cb_pop_front(cb_read, (whole - told) * piece);
            told = whole;
        }
    }

    for (uint32_t s = 0u; s < slots; ++s) {
        const uint32_t uses = (s < pieces) ? ((pieces - 1u - s) / slots + 1u) : 0u;
        const uint32_t need = uses * workers;
        while (true) {
            invalidate_l1_cache();
            if (static_cast<int32_t>(*sem_free_ptr[s] - need) >= 0) {
                break;
            }
        }
    }

    noc_async_write_barrier();
    *there_ptr = 0u;
    mws_fence_word(there_addr);
    mws_mcast_flag_trid(there_addr, flag, others, of_flags);
    noc_async_write_barrier();

    for (uint32_t s = 0u; s < slots; ++s) {
        *sem_free_ptr[s] = 0u;
    }
    mws_fence_word(sem_free_addr[slots - 1u]);

    reset_noc_trid_barrier_counter();
    ncrisc_noc_set_transaction_id(noc_index, write_cmd_buf, 0u);
    ncrisc_noc_set_transaction_id(noc_index, write_reg_cmd_buf, 0u);
    noc_async_atomic_barrier();
}
