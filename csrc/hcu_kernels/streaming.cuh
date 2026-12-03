#pragma once

#include "topk_select_hcu.h"
#include "topk_epilogue.cuh"

namespace topk_select_hcu {

static_assert(MAX_VOCAB_SIZE == column_mask + 1);

template <class Word, int K, int T, bool SingleWave> struct StreamConfig {
    static constexpr int loads = K >= 2048 ? 2 : (sizeof(Word) == 2 ? 4 : 2);
    static constexpr int tile = T * loads;
    static constexpr int depth = K >= 2048 ? 2 : (SingleWave ? 5 : 3);
    static constexpr int capacity = K + 2 * tile;
    using Stages = StagedTiles<Word, T, loads, depth>;
    using Scan = hipcub::BlockScan<int, T>;
    using Sort = hipcub::BlockRadixSort<Entry, T, (K + T - 1) / T>;

    struct Work {
        Entry keys[capacity];
        typename Scan::TempStorage scan;
        Entry wave_min[T / 64];
        unsigned wave_totals[T / 64];
        unsigned equal_counts[64];
        struct {
            Histogram histogram;
            Stages stages;
        } input;
    };
    struct IndexOutput {
        Entry keys[K];
        WindowMap<K> windows;
        typename Scan::TempStorage scan;
    };

    static size_t shared_bytes(const TopkSelectArgs& a) {
        size_t bytes = sizeof(Work);
        if (a.sorted_index && bytes < sizeof(IndexOutput))
            bytes = sizeof(IndexOutput);
        if (a.sorted_value && bytes < sizeof(typename Sort::TempStorage))
            bytes = sizeof(typename Sort::TempStorage);
        return bytes;
    }
};

template <class Word, int K, int T, bool SW>
__device__ int scan_partition(typename StreamConfig<Word, K, T, SW>::Work& w, const Word* x, int start,
                              int stop, int k) {
    using C = StreamConfig<Word, K, T, SW>;
    using Stages = typename C::Stages;
    auto& hist = w.input.histogram;
    auto& pages = w.input.stages;
    int tiles = (max(0, stop - start) + C::tile - 1) / C::tile;
    clear_bins<T>(hist.bins[0]);
    VisitOrder order(start, stop, C::tile, C::depth);
    int positions[C::depth];
    for (int i = 0; i < min(tiles, C::depth); ++i) {
        positions[i] = order.next(C::tile);
        pages.publish(i, Stages::fetch(x, positions[i], stop));
    }
    __syncthreads();
    int kept = 0;
    Entry cutoff = 0;
    int slot = 0;
    int trigger = C::capacity - C::tile;
    if (sizeof(Word) == 2 && tiles - C::depth > 16)
        trigger = min(trigger, k + max(k / 2, C::tile / 4));
    for (int step = 0; step < tiles; ++step) {
        int begin = positions[slot];
        int next = step + C::depth < tiles ? order.next(C::tile) : stop;
        auto future = Stages::fetch(x, next, stop);
        Word raw[C::loads];
        Entry entries[C::loads];
        for (int j = 0; j < C::loads; ++j)
            raw[j] = pages.load(slot, j);
        unsigned mask = survivor_mask(raw, entries, begin + threadIdx.x * C::loads, stop, cutoff, true);
        int prefix, total;
        append_offset<T, false>(__popc(mask), prefix, total, w.wave_totals);
        int dst = kept + prefix;
        while (mask) {
            int j = __ffs(mask) - 1;
            w.keys[dst++] = entries[j];
            atomicAdd(&hist.bins[0][entries[j] >> (payload_bits + 8 * (sizeof(Word) - 1))], 1u);
            mask &= mask - 1;
        }
        kept += total;
        __syncthreads();
        if (step + C::depth < tiles) {
            pages.publish(slot, future);
            positions[slot] = next;
        }
        if (kept > k && (kept > trigger || step + 1 == tiles)) {
            __syncthreads();
            cutoff = compact<Word, T>(w.keys, kept, k, hist, w.wave_totals, w.wave_min);
            kept = k;
            // Once a tight pivot exists, amortize subsequent radix passes over a full tile.
            trigger = C::capacity - C::tile;
        }
        if (++slot == C::depth)
            slot = 0;
        __syncthreads();
    }
    return kept;
}

template <class Word, int K, int T, bool SW>
__device__ void dense_row(typename StreamConfig<Word, K, T, SW>::Work& w, const Word* x, int n, int k) {
    using C = StreamConfig<Word, K, T, SW>;
    Pivot pivot = select_prefix<sizeof(Word), T>(
        n, k, w.input.histogram, [&](int i) { return unsigned(score_bits(x[i], true)); }, false);
    int written = 0, remaining = pivot.equal_quota;
    constexpr int group = 4;
    for (int pos = 0; pos < n; pos += T * group) {
        int base = pos + threadIdx.x * group;
        unsigned higher = 0, equal = 0;
        Entry entry[group];
        for (int j = 0; j < group; ++j) {
            if (base + j < n) {
                entry[j] = pack(x[base + j], base + j, true);
                unsigned score = entry[j] >> payload_bits;
                higher |= unsigned(score > pivot.floor || (!pivot.split && score == pivot.floor)) << j;
                equal |= unsigned(pivot.split && score == pivot.floor) << j;
            }
        }
        int offset, total;
        typename C::Scan(w.scan).ExclusiveSum((__popc(higher) << 16) | __popc(equal), offset, total);
        int quota = max(0, remaining - (offset & 65535));
        int dst = written + (offset >> 16) + min(remaining, offset & 65535);
        for (int j = 0; j < group; ++j) {
            if (higher & (1u << j))
                w.keys[dst++] = entry[j];
            else if ((equal & (1u << j)) && quota > 0) {
                w.keys[dst++] = entry[j];
                --quota;
            }
        }
        int taken = min(remaining, total & 65535);
        remaining -= taken;
        written += (total >> 16) + taken;
        __syncthreads();
    }
}

__device__ inline bool arrive(unsigned* counter, unsigned participants, unsigned& ticket) {
    __threadfence();
    __syncthreads();
    if (!threadIdx.x)
        ticket = __hip_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    bool last = ticket + 1 == participants;
    __syncthreads();
    return last;
}

template <class Word, int K, int T, bool SW>
__device__ bool finish_cluster(typename StreamConfig<Word, K, T, SW>::Work& w, ClusterState& state,
                               unsigned& ticket, Word* scores, unsigned* columns, int part, int parts, int k,
                               int kept) {
    using C = StreamConfig<Word, K, T, SW>;
    int base = part * k;
    for (int j = threadIdx.x; j < k; j += T)
        scores[base + j] = j < kept ? Word(w.keys[j] >> payload_bits) : 0;
    bool scores_last = arrive(&state.scores_done, parts, ticket);
    for (int j = threadIdx.x; j < k; j += T)
        columns[base + j] = j < kept ? unsigned(w.keys[j]) & ((1u << payload_bits) - 1) : 0;
    bool emit = false;
    // The last column publisher and the pivot producer each signal once.
    // The second notification elects the reducer without blocking any workgroup.
    if (arrive(&state.columns_done, parts, ticket))
        emit = arrive(&state.ready, 2, ticket);
    int size = parts * k;
    if (scores_last) {
        auto score = [&](int i) { return unsigned(scores[i]); };
        Pivot pivot = select_prefix<sizeof(Word), T>(size, k, w.input.histogram, score, false);
        if (!threadIdx.x) {
            state.pivot = pivot.floor;
            state.quota = pivot.equal_quota;
            state.split = pivot.split;
        }
        emit |= arrive(&state.ready, 2, ticket);
    }
    if (!emit)
        return false;
    Pivot pivot{state.pivot, state.quota, bool(state.split)};
    unsigned reverse_limit = 0;
    int last_equal_slot = size;
    if (pivot.split) {
        for (int begin = 0; begin < parts; begin += T / 64) {
            int part_id = begin + threadIdx.x / 64, lane = threadIdx.x % 64;
            int matches = 0;
            if (part_id < parts) {
                for (int j = lane; j < k; j += 64)
                    matches += scores[part_id * k + j] == pivot.floor;
            }
            for (int delta = 32; delta; delta /= 2)
                matches += __shfl_down(matches, delta, 64);
            if (!lane && part_id < parts)
                w.equal_counts[part_id] = matches;
        }
        __syncthreads();
        if (threadIdx.x < 64) {
            int lane = threadIdx.x;
            unsigned matches = lane < parts ? w.equal_counts[lane] : 0;
            unsigned sum = matches;
            for (int d = 1; d < 64; d *= 2) {
                unsigned v = __shfl_up(sum, d, 64);
                if (lane >= d)
                    sum += v;
            }
            if (sum - matches < pivot.equal_quota && sum >= pivot.equal_quota)
                w.input.histogram.selected = {unsigned(lane), pivot.equal_quota - (sum - matches), matches};
        }
        __syncthreads();
        Digit boundary = w.input.histogram.selected;
        __syncthreads();
        int first = boundary.bin * k;
        // An early radix exit can cover columns in several partitions. Only the
        // boundary partition and its predecessors may contribute threshold ties.
        last_equal_slot = first + k;
        auto tie_key = [&](int j) { return scores[first + j] == pivot.floor ? columns[first + j] >> 1 : 0u; };
        reverse_limit = select_prefix<3, T>(k, boundary.rank, w.input.histogram, tie_key, false).floor;
    }
    int written = 0;
    constexpr int group = 4;
    for (int pos = 0; pos < size; pos += T * group) {
        int first = pos + group * threadIdx.x;
        Entry match[group];
        unsigned mask = 0;
        for (int j = 0; j < group; ++j) {
            int i = first + j;
            unsigned score = i < size ? scores[i] : 0;
            unsigned payload = (i < size && score >= pivot.floor) ? columns[i] : 0;
            if (payload && (score > pivot.floor || (i < last_equal_slot && (payload >> 1) >= reverse_limit)))
                mask |= 1u << j;
            match[j] = (Entry(score) << payload_bits) | payload;
        }
        int prefix, total;
        append_offset<T, false>(__popc(mask), prefix, total, w.wave_totals);
        int dst = written + prefix;
        while (mask) {
            int j = __ffs(mask) - 1;
            w.keys[dst++] = match[j];
            mask &= mask - 1;
        }
        written += total;
        __syncthreads();
    }
    return true;
}

template <class Word, class Index, int K, int T, bool SW, bool Cluster>
__global__ __launch_bounds__(T) void streaming_topk_kernel(TopkSelectArgs a, void* lists, ClusterState* state,
                                                           int parts) {
    using C = StreamConfig<Word, K, T, SW>;
    extern __shared__ __align__(16) unsigned char lds[];
    auto& w = *reinterpret_cast<typename C::Work*>(lds);
    __shared__ unsigned ticket;
    int row = Cluster ? blockIdx.y : blockIdx.x;
    int part = Cluster ? blockIdx.x : 0;
    int k = a.topk;
    int n = a.end_ptr ? min(int(a.vocab_size), max(0, a.end_ptr[row])) : a.vocab_size;
    const auto* x = static_cast<const Word*>(a.input);
    if (n)
        x += row * a.stride_input_batch;
    int count = min(n, k);
    const bool natural_order = !Cluster && K >= 2048 && n < 32 * k;
    if (n <= k) {
        if (part)
            return;
        for (int j = threadIdx.x; j < n; j += T)
            w.keys[j] = pack(x[j], j, false);
        __syncthreads();
    } else {
        int tiles = (n + C::tile - 1) / C::tile;
        int start = (int64_t(part) * tiles / parts) * C::tile;
        int stop = min(n, int((int64_t(part + 1) * tiles / parts) * C::tile));
        int kept;
        if (natural_order) {
            dense_row<Word, K, T, SW>(w, x, n, k);
            kept = k;
        } else
            kept = scan_partition<Word, K, T, SW>(w, x, start, stop, k);
        if constexpr (Cluster) {
            int64_t list_size = int64_t(a.batch_size) * parts * k;
            auto* payload = static_cast<unsigned*>(lists);
            auto* scores = reinterpret_cast<Word*>(payload + list_size);
            int64_t base = int64_t(row) * parts * k;
            if (!finish_cluster<Word, K, T, SW>(w, state[row], ticket, scores + base, payload + base, part,
                                                parts, k, kept))
                return;
        }
        bool nan = false;
        for (int j = threadIdx.x; j < count; j += T)
            nan |= (w.keys[j] >> payload_bits) == Word(~0u);
        if (__syncthreads_or(nan)) {
            if (a.abort_when_nan_found)
                __builtin_trap();
            if (!threadIdx.x)
                static_cast<Index*>(a.output_index)[row * a.stride_output_index_batch] = 0x3f3f3f3f;
            return;
        }
    }
    if constexpr (sizeof(Word) == 4) {
        if (a.sorted_value) {
            constexpr int items = (K + T - 1) / T;
            Entry regs[items];
            for (int i = 0; i < items; ++i) {
                int j = threadIdx.x * items + i;
                regs[i] = j < count ? w.keys[j] : 0;
            }
            __syncthreads();
            typename C::Sort(*reinterpret_cast<typename C::Sort::TempStorage*>(lds))
                .SortDescending(regs, 0, 8 * sizeof(Word) + payload_bits);
            __syncthreads();
            for (int i = 0; i < items; ++i) {
                int j = threadIdx.x * items + i;
                if (j < count)
                    w.keys[j] = regs[i];
            }
            __syncthreads();
        }
    }
    int tiles = (n + C::tile - 1) / C::tile;
    if (a.sorted_index && n > k && (tiles + parts - 1) / parts > C::depth && !natural_order) {
        auto& window = *reinterpret_cast<typename C::IndexOutput*>(lds);
        index_windows<T, K, C::tile>(window.keys, count, n, window.windows, window.scan);
        if (a.output_value)
            write_outputs<Word, Index, T, true, true>(a, row, count, window.keys, window.windows.gather);
        else
            write_outputs<Word, Index, T, true, false>(a, row, count, window.keys, window.windows.gather);
    } else {
        if (a.output_value)
            write_outputs<Word, Index, T, false, true>(a, row, count, w.keys, nullptr);
        else
            write_outputs<Word, Index, T, false, false>(a, row, count, w.keys, nullptr);
    }
}

template <class Word, class Index, int K, int T, bool SW, bool Cluster>
void launch_streaming(const TopkSelectArgs& args, void* lists, ClusterState* state, int parts) {
    dim3 grid = Cluster ? dim3(parts, args.batch_size) : dim3(args.batch_size);
    size_t bytes = StreamConfig<Word, K, T, SW>::shared_bytes(args);
    hipLaunchKernelGGL((streaming_topk_kernel<Word, Index, K, T, SW, Cluster>), grid, dim3(T), bytes,
                       args.stream, args, lists, state, parts);
}

} // namespace topk_select_hcu
