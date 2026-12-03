#pragma once

#include "staged_tiles.cuh"
#include <type_traits>
#include <hipcub/block/block_radix_sort.hpp>

namespace topk_select_hcu {

template <int K> struct WindowMap {
    static constexpr int batch = 512;
    unsigned offsets[batch];
    int gather[K];
};

template <int T, int K, int Tile>
__device__ void index_windows(const Entry* keys, int count, int n, WindowMap<K>& map,
                              typename hipcub::BlockScan<int, T>::TempStorage& scan) {
    int dst_base = 0;
    for (int base = 0; base * Tile < n; base += map.batch) {
        for (int j = threadIdx.x; j < map.batch; j += T)
            map.offsets[j] = 0;
        __syncthreads();
        for (int j = threadIdx.x; j < count; j += T) {
            unsigned w = column_of(keys[j]) / Tile - base;
            if (w < map.batch)
                atomicAdd(&map.offsets[w], 1u);
        }
        __syncthreads();
        for (int i = 0; i < map.batch; i += T) {
            int w = i + threadIdx.x, start, total;
            hipcub::BlockScan<int, T>(scan).ExclusiveSum(int(map.offsets[w]), start, total);
            map.offsets[w] = dst_base + start;
            dst_base += total;
            __syncthreads();
        }
        for (int j = threadIdx.x; j < count; j += T) {
            unsigned w = column_of(keys[j]) / Tile;
            if (w - base < map.batch && (j == 0 || column_of(keys[j - 1]) / Tile != w))
                map.offsets[w - base] -= j;
        }
        __syncthreads();
        for (int j = threadIdx.x; j < count; j += T) {
            unsigned w = column_of(keys[j]) / Tile - base;
            if (w < map.batch)
                map.gather[j + map.offsets[w]] = j;
        }
        __syncthreads();
    }
}

template <class V, int W> __device__ void store_group(V* output, int base, int limit, const V (&v)[W]) {
    if (base >= limit)
        return;
    if (base + W <= limit && !(reinterpret_cast<uintptr_t>(output + base) % (sizeof(V) * W))) {
        using Store = std::conditional_t<sizeof(V) * W == 16, CacheLine,
                                         std::conditional_t<sizeof(V) * W == 8, CachePair, unsigned>>;
        static_assert(sizeof(Store) == sizeof(v));
        Store line;
        __builtin_memcpy(&line, v, sizeof(line));
        __builtin_nontemporal_store(line, reinterpret_cast<Store*>(output + base));
    } else {
        for (int j = 0; j < W && base + j < limit; ++j)
            output[base + j] = v[j];
    }
}

template <class Word, class Index, int T, bool Indexed, bool Values>
__device__ void write_outputs(const TopkSelectArgs& a, int row, int count, const Entry* keys,
                              const int* map) {
    constexpr int group = 16 / sizeof(Index);
    auto* idx = static_cast<Index*>(a.output_index) + row * a.stride_output_index_batch;
    Word* val = Values ? static_cast<Word*>(a.output_value) + row * a.stride_output_value_batch : nullptr;
    const int offset = a.output_idx_offset ? a.output_idx_offset[row] : 0;
    Word fill = sizeof(Word) == 2 ? a.value_oob_fill_bits : __float_as_uint(a.value_oob_fill_value);
    for (int pos = group * threadIdx.x; pos < a.topk; pos += T * group) {
        Index indices[group];
        Word values[group];
        for (int j = 0; j < group; ++j) {
            int i = pos + j;
            Entry e = i < count ? keys[Indexed ? map[i] : i] : 0;
            indices[j] = i < count ? Index(int64_t(column_of(e)) + offset) : Index(a.idx_oob_fill_value);
            if constexpr (Values)
                values[j] = i < count ? unpack<Word>(e) : fill;
        }
        store_group(idx, pos, a.topk, indices);
        if constexpr (Values)
            store_group(val, pos, a.topk, values);
    }
}

} // namespace topk_select_hcu
