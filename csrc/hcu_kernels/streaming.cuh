#pragma once

#include "kernel.h"
#include "radix.cuh"

#include <type_traits>

#include <hipcub/block/block_radix_sort.hpp>
#include <hipcub/block/block_scan.hpp>

namespace topk_select_hcu {

static_assert(MAX_VOCAB_SIZE == column_mask + 1);

template <class Word>
__device__ Entry make_entry(Word bits, int col, bool check_nan) {
    constexpr unsigned sign = 1u << (8 * sizeof(Word) - 1);
    constexpr unsigned inf = sizeof(Word) == 2 ? 0x7f80u : 0x7f800000u;
    unsigned score = check_nan && (bits & (sign - 1)) > inf ? unsigned(Word(~0u)) : order_key(bits);
    return (Entry(score) << column_bits) | (column_mask - col);
}

enum class Phase { row, partition, merge };

template <class Word, int Loads, bool Merge>
__device__ void read_tile(Entry (&entries)[Loads], const Word* x, const Entry* lists,
                          int start, int stop, bool check_nan) {
    int col = start + threadIdx.x * Loads;
    if constexpr (!Merge && Loads > 1) {
        if (col + Loads <= stop && reinterpret_cast<uintptr_t>(x + col) % (sizeof(Word) * Loads) == 0) {
            Word words[Loads];
            __builtin_memcpy(words, __builtin_assume_aligned(x + col, sizeof(Word) * Loads), sizeof(words));
            for (int j = 0; j < Loads; ++j) entries[j] = make_entry(words[j], col + j, check_nan);
            return;
        }
    }
    for (int j = 0; j < Loads; ++j) {
        int i = col + j;
        entries[j] = i >= stop ? 0 : (Merge ? lists[i] : make_entry(x[i], i, check_nan));
    }
}

// Each partition keeps its best k in LDS. A second launch merges those lists
// on the same stream: a global handoff in place of CUDA cluster shared memory.
template <class Word, class Index, int Items, Phase phase>
__global__ void streaming_topk_kernel(TopkSelectArgs args, Entry* partials, int parts) {
    constexpr bool Merge = phase == Phase::merge;
    constexpr bool wide = Items >= 16;
    constexpr int capacity = wide ? threads * Items / 2 + 2048 : threads * Items;
    constexpr int loads = wide ? 2 : (Items <= 2 ? 1 : Items / 4);
    constexpr int tile = threads * loads;
    using Sort = hipcub::BlockRadixSort<Entry, threads, wide ? 4 : Items>;
    using Scan = hipcub::BlockScan<int, threads>;
    __shared__ union {
        std::conditional_t<wide, RadixStorage, typename Sort::TempStorage> sort;
        typename Scan::TempStorage scan;
    } tmp;
    __shared__ Entry candidates[capacity];
    const int tid = threadIdx.x, row = phase == Phase::row ? blockIdx.x : blockIdx.y, part = blockIdx.x;
    const int k = args.topk;
    const int n = args.end_ptr ? min(int(args.vocab_size), max(0, args.end_ptr[row])) : int(args.vocab_size);
    const int count = min(n, k);
    const auto* x = static_cast<const Word*>(args.input) + row * args.stride_input_batch;
    Entry* lists = phase == Phase::row ? nullptr : partials + int64_t(row) * parts * k;
    const int chunk = phase == Phase::row ? n : (n + parts - 1) / parts;
    const int start = phase == Phase::partition ? part * chunk : 0;
    const int stop = Merge ? parts * k : min(start + chunk, n);
    const bool direct = n <= k && !args.sorted_value;

    int kept = 0;
    Entry cutoff = 0;
    if (!direct) {
        // Coalesced, predicated register tiles replace the TMA load. While
        // processing a tile, issue the next tile's reads before its LDS scan.
        const unsigned tiles = (max(0, stop - start) + tile - 1) / tile;
        const bool permute = !Merge && tiles >= 8;
        unsigned segment = permute ? 0x22262226u % tiles : 0;
        const unsigned stride = permute ? 0xB559EB75u % tiles : 1;
        Entry incoming[loads];
        read_tile<Word, loads, Merge>(incoming, x, lists, start + segment * tile, stop, n > k);
        for (unsigned step = 0; step < tiles; ++step) {
            segment += stride;
            if (segment >= tiles) segment -= tiles;
            Entry current[loads];
            unsigned mask = 0;
            for (int j = 0; j < loads; ++j) {
                current[j] = incoming[j];
                if (current[j] > cutoff) mask |= 1u << j;
            }
            if (step + 1 < tiles)
                read_tile<Word, loads, Merge>(incoming, x, lists, start + segment * tile, stop, n > k);

            int prefix, total;
            Scan(tmp.scan).ExclusiveSum(__popc(mask), prefix, total);
            int dst = kept + prefix;
            while (mask) {
                int j = __ffs(mask) - 1;
                candidates[dst++] = current[j];
                mask &= mask - 1;
            }
            kept += total;
            __syncthreads();
            if constexpr (wide) {
                if (kept > capacity - tile || (step + 1 == tiles && kept > k)) {
                    cutoff = compact_large<Word>(candidates, kept, k, tmp.sort, tmp.scan);
                    kept = k;
                }
            } else if (kept > capacity - tile || (step + 1 == tiles && kept)) {
                Entry keys[Items];
                for (int j = 0; j < Items; ++j) {
                    int i = tid * Items + j;
                    keys[j] = i < kept ? candidates[i] : 0;
                }
                Sort(tmp.sort).SortDescending(keys, 0, 8 * sizeof(Word) + column_bits);
                kept = min(kept, k);
                for (int j = 0; j < Items; ++j) {
                    int i = tid * Items + j;
                    if (i < kept) candidates[i] = keys[j];
                }
                __syncthreads();
                if (kept == k) cutoff = candidates[k - 1];
                __syncthreads();
            }
        }
    }

    if constexpr (phase == Phase::partition) {
        if (!direct) {
            for (int j = tid; j < k; j += threads)
                lists[part * k + j] = j < kept ? candidates[j] : 0;
        }
    } else {
        auto* idx = static_cast<Index*>(args.output_index) + row * args.stride_output_index_batch;
        bool nan = false;
        if (n > k) {
            if constexpr (wide) {
                for (int j = tid; j < count; j += threads)
                    nan |= (candidates[j] >> column_bits) == Word(~0u);
                nan = __syncthreads_or(nan);
            } else {
                nan = (candidates[0] >> column_bits) == Word(~0u);
            }
        }
        if (nan) {
            if (args.abort_when_nan_found) __builtin_trap();
            if (!tid) idx[0] = 0x3f3f3f3f;
            return;
        }
        if constexpr (wide) {
            if (!direct && (args.sorted_index || args.sorted_value))
                sort_large_output(candidates, count, args.sorted_index);
        } else if (args.sorted_index && !direct) {
            Entry keys[Items];
            for (int j = 0; j < Items; ++j) {
                int i = tid * Items + j;
                keys[j] = i < count ? candidates[i] : 0;
            }
            // Low bits encode the complement of the column. All valid columns
            // are strictly below column_mask (width < 2^23).
            Sort(tmp.sort).SortDescending(keys, 0, column_bits);
            for (int j = 0; j < Items; ++j) {
                int i = tid * Items + j;
                if (i < count) candidates[i] = keys[j];
            }
            __syncthreads();
        }
        const int offset = args.output_idx_offset ? args.output_idx_offset[row] : 0;
        const Word fill = sizeof(Word) == 2 ? args.value_oob_fill_bits : __float_as_uint(args.value_oob_fill_value);
        for (int j = tid; j < k; j += threads) {
            int col = j < count ? (direct ? j : int(column_mask - (candidates[j] & column_mask))) : -1;
            idx[j] = col < 0 ? Index(args.idx_oob_fill_value) : Index(int64_t(col) + offset);
            if (args.output_value)
                static_cast<Word*>(args.output_value)[row * args.stride_output_value_batch + j] = col < 0 ? fill : x[col];
        }
    }
}

template <class Word, class Index, int Items>
void launch_streaming(const TopkSelectArgs& args, Entry* partials, int parts) {
    if (parts == 1) {
        hipLaunchKernelGGL((streaming_topk_kernel<Word, Index, Items, Phase::row>),
                           dim3(args.batch_size), dim3(threads), 0, args.stream, args, nullptr, 1);
        return;
    }
    hipLaunchKernelGGL((streaming_topk_kernel<Word, Index, Items, Phase::partition>),
                       dim3(parts, args.batch_size), dim3(threads), 0, args.stream, args, partials, parts);
    hipLaunchKernelGGL((streaming_topk_kernel<Word, Index, Items, Phase::merge>),
                       dim3(1, args.batch_size), dim3(threads), 0, args.stream, args, partials, parts);
}

}  // namespace topk_select_hcu
