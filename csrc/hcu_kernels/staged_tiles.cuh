#pragma once

#include "radix.cuh"

namespace topk_select_hcu {

struct VisitOrder {
    int first, length;
    int current, stride, prefix, step;
    bool sequential;

    __device__ VisitOrder(int begin, int end, int tile, int depth)
        : first(begin), length(max(0, end - begin)), step(0) {
        prefix = length ? (length - 1) / tile : 0;
        sequential = prefix + 1 <= depth;
        current = prefix >= 8 ? 0x22262226u % prefix : 0;
        stride = prefix >= 8 ? 0xB559EB75u % prefix : 1;
    }

    __device__ int next(int tile) {
        if (sequential)
            return first + step++ * tile;
        if (step++ == 0)
            return first + prefix * tile;
        int result = first + current * tile;
        current += stride;
        if (current >= prefix)
            current -= prefix;
        return result;
    }
};

using CacheLine = unsigned __attribute__((ext_vector_type(4), may_alias));
using CachePair = unsigned __attribute__((ext_vector_type(2), may_alias));

template <class Word, int Width> struct alignas(sizeof(Word) * Width) Vector {
    Word v[Width];
};

template <class Word, int T, int Loads, int Depth> struct StagedTiles {
    static constexpr int tile = T * Loads;
    static constexpr int width = 16 / sizeof(Word);
    static constexpr int vectors = tile / width;
    alignas(16) Vector<Word, width> data[Depth][vectors];

    __device__ static unsigned bank(unsigned vec) { return vec ^ ((vec >> 3) & 7); }

    __device__ static Vector<Word, width> fetch(const Word* x, int start, int end) {
        Vector<Word, width> result{};
        int base = start + int(threadIdx.x) * width;
        if (threadIdx.x < vectors && base < end) {
            if (base + width <= end && !(reinterpret_cast<uintptr_t>(x + base) & 15)) {
                auto v = __builtin_nontemporal_load(reinterpret_cast<const CacheLine*>(x + base));
                __builtin_memcpy(&result, &v, 16);
            } else {
                for (int j = 0; j < width; ++j)
                    if (base + j < end)
                        result.v[j] = x[base + j];
            }
        }
        return result;
    }

    __device__ void publish(unsigned slot, Vector<Word, width> v) {
        if (threadIdx.x < vectors)
            data[slot][bank(threadIdx.x)] = v;
    }

    __device__ Word load(unsigned slot, int j) const {
        unsigned col = threadIdx.x * Loads + j;
        return data[slot][bank(col / width)].v[col % width];
    }
};

template <class Word, int Loads>
__device__ unsigned survivor_mask(const Word (&bits)[Loads], Entry (&keys)[Loads], int col, int stop,
                                  Entry cutoff, bool check_nan) {
    unsigned mask = 0;
    for (int j = 0; j < Loads; ++j)
        keys[j] = pack(bits[j], col + j, check_nan);
    if constexpr (sizeof(Word) == 2 && Loads >= 2) {
        using Pair = unsigned short __attribute__((ext_vector_type(2)));
        Word limit = Word(cutoff >> payload_bits);
        Pair limits = {limit, limit};
        for (int j = 0; j < Loads; j += 2) {
            Pair scores = {Word(keys[j] >> payload_bits), Word(keys[j + 1] >> payload_bits)};
            auto above = scores > limits;
            auto equal = scores == limits;
            for (int v = 0; v < 2; ++v)
                mask |= unsigned(col + j + v < stop && (above[v] || (equal[v] && keys[j + v] > cutoff)))
                        << (j + v);
        }
    } else {
        for (int j = 0; j < Loads; ++j)
            mask |= unsigned(col + j < stop && keys[j] > cutoff) << j;
    }
    return mask;
}

} // namespace topk_select_hcu
