#pragma once

#include "common.cuh"
#include <hipcub/block/block_scan.hpp>

namespace topk_select_hcu {

using Entry = uint64_t;
constexpr unsigned column_bits = 23;
constexpr unsigned column_mask = (1u << column_bits) - 1;
using CandidateScan = hipcub::BlockScan<int, threads>;

struct RadixStorage {
    unsigned bins[256];
    Entry prefix;
    int rank;
};

template <class Word>
__device__ Entry compact_large(Entry* candidates, int count, int k, RadixStorage& hist,
                               CandidateScan::TempStorage& scan) {
    const int tid = threadIdx.x;
    if (!tid) {
        hist.prefix = 0;
        hist.rank = k;
    }
    __syncthreads();
    Entry mask = 0;
    constexpr int first_shift = (8 * sizeof(Word) + column_bits - 1) / 8 * 8;
    for (int shift = first_shift; shift >= 0; shift -= 8) {
        Entry prefix = hist.prefix;
        hist.bins[tid] = 0;
        __syncthreads();
        for (int j = tid; j < count; j += threads) {
            Entry key = candidates[j];
            if ((key & mask) == prefix) atomicAdd(&hist.bins[(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (!tid) {
            int rank = hist.rank;
            for (int digit = 255; digit >= 0; --digit) {
                if (rank <= int(hist.bins[digit])) {
                    hist.prefix = prefix | (Entry(digit) << shift);
                    hist.rank = rank;
                    break;
                }
                rank -= hist.bins[digit];
            }
        }
        mask |= Entry(255) << shift;
        __syncthreads();
    }
    const Entry pivot = hist.prefix;
    __syncthreads();
    int written = 0;
    for (int pos = 0; pos < count; pos += threads) {
        Entry key = pos + tid < count ? candidates[pos + tid] : 0;
        const int keep = key >= pivot;
        int prefix, total;
        CandidateScan(scan).ExclusiveSum(keep, prefix, total);
        __syncthreads();
        if (keep) candidates[written + prefix] = key;
        written += total;
        __syncthreads();
    }
    return pivot;
}

__device__ inline void sort_large_output(Entry* candidates, int count, bool by_index) {
    int span = 1;
    while (span < count) span *= 2;
    for (int i = count + threadIdx.x; i < span; i += threads) candidates[i] = 0;
    __syncthreads();
    for (int size = 2; size <= span; size *= 2) {
        for (int stride = size / 2; stride; stride /= 2) {
            for (int i = threadIdx.x; i < span / 2; i += threads) {
                int left = 2 * i - (i & (stride - 1)), right = left + stride;
                Entry a = candidates[left], b = candidates[right];
                bool swap = by_index ? (b & column_mask) > (a & column_mask) : b > a;
                if (swap != bool(left & size)) {
                    candidates[left] = b;
                    candidates[right] = a;
                }
            }
            __syncthreads();
        }
    }
}

}  // namespace topk_select_hcu
