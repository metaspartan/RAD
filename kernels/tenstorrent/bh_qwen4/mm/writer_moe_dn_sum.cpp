#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static inline constexpr uint32_t sum_word_of(uint32_t k) {
    return 4u * (k / 3u) + 1u + (k % 3u);
}

void kernel_main() {
    uint32_t sub_idx = get_arg_val<uint32_t>(0);
    uint32_t n_sub = get_arg_val<uint32_t>(1);
    uint32_t mt = get_arg_val<uint32_t>(2);
    uint32_t ready_sem_id = get_arg_val<uint32_t>(3);
    uint32_t fetched0_sem_id = get_arg_val<uint32_t>(4);
    uint32_t fetched1_sem_id = get_arg_val<uint32_t>(5);
    uint8_t cx[13];
    uint8_t cy[13];
    for (uint32_t h = 0u; h < n_sub; ++h) {
        uint32_t pk = get_arg_val<uint32_t>(6u + h);
        cx[h] = static_cast<uint8_t>((pk >> 8) & 0xFFu);
        cy[h] = static_cast<uint8_t>(pk & 0xFFu);
    }

    constexpr tt::CBIndex cb_in = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_runs = tt::CBIndex::c_5;
    constexpr tt::CBIndex cb_mail = tt::CBIndex::c_6;
    constexpr tt::CBIndex cb_notes = tt::CBIndex::c_9;
    constexpr tt::CBIndex cb_y = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_sums = tt::CBIndex::c_17;
    constexpr tt::CBIndex cb_added = tt::CBIndex::c_21;

    const uint32_t mail_base = get_write_ptr(cb_mail);
    const uint32_t in_base = get_write_ptr(cb_in);
    const uint32_t runs_base = get_write_ptr(cb_runs);
    const uint32_t y_base = get_write_ptr(cb_y);
    const uint32_t sums_base = get_write_ptr(cb_sums);

    const uint32_t ready_sem_addr = get_semaphore(ready_sem_id);
    const uint32_t fetched_sem_addr[2] = {get_semaphore(fetched0_sem_id), get_semaphore(fetched1_sem_id)};
    volatile tt_l1_ptr uint32_t* ready_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_sem_addr);
    volatile tt_l1_ptr uint32_t* fetched_ptr[2] = {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(fetched_sem_addr[0]),
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(fetched_sem_addr[1])
    };

    volatile uint32_t* m32 = reinterpret_cast<volatile uint32_t*>(mail_base);
    uint32_t mail_words = n_sub * 3u * 16u;
    for (uint32_t k = 0u; k < mail_words; k += 4u) {
        m32[k] = 0u;
    }
    { const uint32_t f = m32[mail_words - 4u]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }

    uint32_t my_tm0 = (sub_idx * mt) / n_sub;
    uint32_t my_tm1 = ((sub_idx + 1u) * mt) / n_sub;
    uint32_t sum_bytes = (my_tm1 - my_tm0) * 8u * 4096u;
    if (sum_bytes > 0u) {
        volatile uint32_t* s32 = reinterpret_cast<volatile uint32_t*>(sums_base);
        for (uint32_t k = 0u; k < 64u; ++k) {
            s32[k] = 0u;
        }
        { const uint32_t f = s32[63]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
        uint32_t have = 256u;
        uint64_t self_base = get_noc_addr(cx[sub_idx], cy[sub_idx], sums_base);
        while (have < sum_bytes) {
            uint32_t most = (have < NOC_MAX_BURST_SIZE) ? have : NOC_MAX_BURST_SIZE;
            uint32_t left = sum_bytes - have;
            uint32_t n = (left < most) ? left : most;
            noc_async_write_one_packet(sums_base, self_base + have, n);
            if (have <= NOC_MAX_BURST_SIZE) {
                noc_async_write_barrier();
            }
            have += n;
        }
        noc_async_write_barrier();
    }

    for (uint32_t h = 0u; h < n_sub; ++h) {
        noc_semaphore_inc(get_noc_addr(cx[h], cy[h], ready_sem_addr), 1u);
    }
    noc_async_atomic_barrier();

    bool ready_seen = false;
    bool worker_over = false;
    uint32_t told = 0u;
    uint32_t freed = 0u;
    uint32_t sent[13] = {};
    uint32_t pairs_of[2] = {0u, 0u};

    struct Fetch {
        uint32_t worker;
        uint32_t place;
        uint32_t pairs;
        uint32_t tiles;
    };
    Fetch fetch[4];
    uint32_t asked = 0u;
    uint32_t got = 0u;
    uint32_t added = 0u;
    uint32_t at = 0u;
    uint32_t waiting = 0u;
    uint32_t heard[13] = {};
    uint32_t ended = 0u;
    uint32_t who = 0u;
    uint32_t left = 0u;
    uint32_t place = 0u;
    uint32_t first = 0u;
    uint32_t before = 0u;
    bool home_over = false;

    auto send_note = [&](uint32_t home, uint32_t note_addr) {
        uint32_t seq = ++sent[home];
        volatile uint32_t* to = reinterpret_cast<volatile uint32_t*>(note_addr);
        to[0] = seq;
        to[4] = seq;
        to[8] = seq;
        to[12] = seq;
        { const uint32_t f = to[12]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
        uint32_t dst_off = (sub_idx * 3u + ((seq - 1u) % 3u)) * 64u;
        noc_async_write_one_packet(note_addr, get_noc_addr(cx[home], cy[home], mail_base + dst_off), 64u);
    };

    auto here = [&](uint32_t w) -> bool {
        uint32_t seq = heard[w] + 1u;
        const volatile uint32_t* p = reinterpret_cast<const volatile uint32_t*>(mail_base + (w * 3u + (heard[w] % 3u)) * 64u);
        return p[0] == seq && p[4] == seq && p[8] == seq && p[12] == seq;
    };

    while (!(worker_over && freed == told && home_over)) {
        invalidate_l1_cache();

        if (freed < told) {
            uint32_t sl = freed & 1u;
            if (*fetched_ptr[sl] == pairs_of[sl]) {
                *fetched_ptr[sl] = 0u;
                { const uint32_t f = *fetched_ptr[sl]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                cb_pop_front(cb_y, 8u);
                ++freed;
            }
        }

        if (!ready_seen && *ready_ptr == n_sub) {
            *ready_ptr = 0u;
            { const uint32_t f = *ready_ptr; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
            ready_seen = true;
        }

        if (!worker_over && ready_seen && cb_pages_available_at_front(cb_notes, 1u)) {
            uint32_t notes_ptr = get_read_ptr(cb_notes);
            const volatile uint32_t* hdr = reinterpret_cast<const volatile uint32_t*>(notes_ptr);
            uint32_t count = hdr[0];
            uint32_t n_pairs = hdr[1];
            if (n_pairs == 0u) {
                volatile uint32_t* end_note = reinterpret_cast<volatile uint32_t*>(notes_ptr);
                end_note[sum_word_of(0u)] = 0u;
                for (uint32_t h = 0u; h < n_sub; ++h) {
                    send_note(h, notes_ptr);
                    noc_async_writes_flushed();
                }
                cb_pop_front(cb_notes, 1u);
                worker_over = true;
            } else if ((told - freed) < 2u && cb_pages_available_at_front(cb_y, (told - freed + 1u) * 8u)) {
                uint32_t pl = told & 1u;
                pairs_of[pl] = n_pairs;
                for (uint32_t k = 1u; k <= count; ++k) {
                    uint32_t n_addr = notes_ptr + (k << 6);
                    volatile uint32_t* np = reinterpret_cast<volatile uint32_t*>(n_addr);
                    uint32_t h = np[0];
                    np[sum_word_of(0u)] = np[sum_word_of(0u)] | (pl << 16);
                    send_note(h, n_addr);
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_notes, 1u);
                ++told;
            }
        }

        if (got < asked && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (got & 3u))) {
            const Fetch& f = fetch[got & 3u];
            cb_push_back(cb_in, f.tiles);
            cb_push_back(cb_runs, 1u);
            noc_semaphore_inc(get_noc_addr(cx[f.worker], cy[f.worker], fetched_sem_addr[f.place]), f.pairs);
            waiting -= f.tiles;
            ++got;
        }
        while (cb_pages_available_at_front(cb_added, 1u)) {
            cb_pop_front(cb_added, 1u);
            ++added;
        }

        if (!home_over) {
            if (ended == n_sub) {
                if (got == asked && (asked - added) < 8u && cb_pages_reservable_at_back(cb_runs, 1u)) {
                    volatile uint32_t* rp = reinterpret_cast<volatile uint32_t*>(runs_base + ((asked & 7u) << 7));
                    rp[0] = 0u;
                    { const uint32_t f = rp[0]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                    cb_push_back(cb_runs, 1u);
                    home_over = true;
                }
            } else {
                if (left == 0u) {
                    for (uint32_t k = 0u; k < n_sub && !here(who); ++k) {
                        who = (who + 1u == n_sub) ? 0u : (who + 1u);
                    }
                    if (here(who)) {
                        const volatile uint32_t* np = reinterpret_cast<const volatile uint32_t*>(mail_base + (who * 3u + (heard[who] % 3u)) * 64u);
                        uint32_t what = np[sum_word_of(0u)];
                        left = (what >> 8) & 0xFFu;
                        if (left == 0u) {
                            ++heard[who];
                            ++ended;
                        } else {
                            first = what & 0xFFu;
                            place = what >> 16;
                            before = 0u;
                        }
                    }
                }
                if (left > 0u && (asked - got) < 4u && (asked - added) < 8u) {
                    uint32_t fits = (16u - at) << 2;
                    uint32_t n = (left < fits) ? left : fits;
                    uint32_t tiles = (n + 3u) >> 2;
                    if (cb_pages_reservable_at_back(cb_in, waiting + tiles) &&
                        cb_pages_reservable_at_back(cb_runs, (asked - got) + 1u)) {
                        const volatile uint32_t* from = reinterpret_cast<const volatile uint32_t*>(mail_base + (who * 3u + (heard[who] % 3u)) * 64u);
                        volatile uint32_t* to = reinterpret_cast<volatile uint32_t*>(runs_base + ((asked & 7u) << 7));
                        auto row_at = [&](uint32_t k) -> uint32_t {
                            return (from[sum_word_of(1u + k / 3u)] >> ((k % 3u) * 10u)) & 1023u;
                        };
                        to[0] = n;
                        for (uint32_t k = 0u; k < n; k += 2u) {
                            uint32_t r0 = row_at(before + k);
                            uint32_t r1 = (k + 1u < n) ? row_at(before + k + 1u) : 0u;
                            to[1u + (k >> 1)] = r0 | (r1 << 16);
                        }
                        { const uint32_t f = to[1u + ((n - 1u) >> 1)]; asm volatile("addi zero, %0, 0" :: "r"(f) : "memory"); }
                        noc_async_read_set_trid(1u + (asked & 3u));
                        noc_async_read_one_packet(
                            get_noc_addr(cx[who], cy[who], y_base + ((place << 5) + first + before) * 512u),
                            in_base + (at << 11),
                            n * 512u
                        );
                        fetch[asked & 3u] = {who, place, n, tiles};
                        waiting += tiles;
                        at += tiles;
                        if (at == 16u) {
                            at = 0u;
                        }
                        before += n;
                        left -= n;
                        ++asked;
                        if (left == 0u) {
                            ++heard[who];
                            who = (who + 1u == n_sub) ? 0u : (who + 1u);
                        }
                    }
                }
            }
        }
    }

    noc_async_read_set_trid(0u);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
