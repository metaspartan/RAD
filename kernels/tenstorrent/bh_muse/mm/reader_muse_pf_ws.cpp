#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

struct MwsTaken {
    uint32_t cb;
    uint32_t tiles;
    uint32_t times;
    uint16_t seen;

    MwsTaken(uint32_t cb_idx, uint32_t step_tiles)
        : cb(cb_idx),
          tiles(step_tiles),
          times(0u),
          seen(static_cast<uint16_t>(*get_cb_tiles_acked_ptr(cb_idx))) {}

    FORCE_INLINE uint32_t now() {
        const uint16_t cur = static_cast<uint16_t>(*get_cb_tiles_acked_ptr(cb));
        while (static_cast<uint16_t>(cur - seen) >= tiles) {
            seen = static_cast<uint16_t>(seen + tiles);
            ++times;
        }
        return times;
    }
};

}

void kernel_main() {
    constexpr uint32_t kt = get_compile_time_arg_val(0);
    constexpr uint32_t block = get_compile_time_arg_val(1);
    constexpr uint32_t rows = get_compile_time_arg_val(2);
    constexpr uint32_t turns = get_compile_time_arg_val(3);
    constexpr uint32_t passes = get_compile_time_arg_val(4);
    constexpr uint32_t slots = get_compile_time_arg_val(5);
    constexpr uint32_t mt = get_compile_time_arg_val(6);

    constexpr uint32_t blocks = kt / block;
    constexpr uint32_t piece = rows * block;
    constexpr uint32_t pieces = passes * turns * blocks;
    constexpr tt::CBIndex cb_x = tt::CBIndex::c_0;

    if (pieces == 0u || mt == 0u) {
        return;
    }

    const uint32_t root_x = get_arg_val<uint32_t>(0);
    const uint32_t root_y = get_arg_val<uint32_t>(1);
    const uint32_t sem_there_id = get_arg_val<uint32_t>(2);

    uint64_t root_free_noc[8];
    for (uint32_t s = 0u; s < slots; ++s) {
        const uint32_t sem_addr = get_semaphore(get_arg_val<uint32_t>(3u + s));
        root_free_noc[s] = get_noc_addr(root_x, root_y, sem_addr);
    }

    const uint32_t there_addr = get_semaphore(sem_there_id);
    volatile tt_l1_ptr uint32_t* there_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(there_addr);

    MwsTaken taken(cb_x, piece);
    uint32_t came = 0u;
    uint32_t free_cnt = 0u;

    while (free_cnt < pieces) {
        invalidate_l1_cache();
        const uint32_t target = *there_ptr;
        while (static_cast<int32_t>(target - came) > 0) {
            cb_push_back(cb_x, piece);
            ++came;
        }
        const uint32_t now = taken.now();
        while (free_cnt < now) {
            noc_semaphore_inc(root_free_noc[free_cnt % slots], 1u);
            ++free_cnt;
        }
    }

    noc_async_atomic_barrier();
}
