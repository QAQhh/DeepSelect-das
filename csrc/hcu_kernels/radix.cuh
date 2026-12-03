#pragma once

#include "common.cuh"
#include <hipcub/block/block_scan.hpp>

namespace topk_select_hcu {

using Entry = uint64_t;
constexpr unsigned column_bits = 23;
constexpr unsigned column_mask = (1u << column_bits) - 1;
constexpr unsigned payload_bits = column_bits + 1;

template <class Word> __device__ Word score_bits(Word bits, bool check_nan) {
    constexpr unsigned sign = 1u << (8 * sizeof(Word) - 1);
    constexpr unsigned inf = sizeof(Word) == 2 ? 0x7f80u : 0x7f800000u;
    return check_nan && (bits & (sign - 1)) > inf ? Word(~0u) : Word(order_key(bits));
}

template <class Word> __device__ Entry pack(Word bits, unsigned column, bool check_nan) {
    constexpr unsigned sign = 1u << (8 * sizeof(Word) - 1);
    return (Entry(score_bits(bits, check_nan)) << payload_bits) | ((column_mask - column) << 1) |
           (bits == sign);
}

__device__ inline unsigned column_of(Entry e) { return column_mask - ((e >> 1) & column_mask); }

template <class Word> __device__ Word unpack(Entry e) {
    constexpr unsigned sign = 1u << (8 * sizeof(Word) - 1);
    Word key = Word(e >> payload_bits);
    if (key == sign)
        return (e & 1) ? Word(sign) : Word(0);
    return Word(key ^ ((key & sign) ? Word(sign) : Word(~0u)));
}

template <int T, bool SingleBit>
__device__ void append_offset(int count, int& offset, int& total, unsigned* wave_totals) {
    const int lane = threadIdx.x & 63, wave = threadIdx.x / 64;
    int inclusive;
    if constexpr (SingleBit) {
        unsigned long long mask = __ballot(count != 0);
        unsigned before = __builtin_amdgcn_mbcnt_lo(unsigned(mask), 0);
        before = __builtin_amdgcn_mbcnt_hi(unsigned(mask >> 32), before);
        inclusive = before + count;
        if (lane == 0)
            wave_totals[wave] = __popcll(mask);
    } else {
        float sum = float(count);
        for (int delta = 1; delta < 64; delta *= 2) {
            float other = __shfl_up(sum, delta, 64);
            if (lane >= delta)
                sum += other;
        }
        inclusive = int(sum);
        if (lane == 63)
            wave_totals[wave] = inclusive;
    }
    __syncthreads();
    offset = inclusive - count;
    total = 0;
    for (int w = 0; w < T / 64; ++w) {
        unsigned size = wave_totals[w];
        if (w < wave)
            offset += size;
        total += size;
    }
    __syncthreads();
}

struct Digit {
    unsigned bin;
    unsigned rank;
    unsigned population;
};

struct Histogram {
    alignas(16) unsigned bins[2][256];
    Digit selected;
};

template <int T> __device__ void clear_bins(unsigned* bins) {
    if (threadIdx.x < 64)
        reinterpret_cast<uint4*>(bins)[threadIdx.x] = make_uint4(0, 0, 0, 0);
}

__device__ inline Digit choose_digit(const unsigned* bins, unsigned rank, Digit& selected) {
    unsigned lane = threadIdx.x;
    if (lane < 64) {
        uint4 counts = reinterpret_cast<const uint4*>(bins)[63 - lane];
        unsigned sum = counts.x + counts.y + counts.z + counts.w;
        unsigned inclusive = sum;
        for (unsigned d = 1; d < 64; d *= 2) {
            unsigned v = __shfl_up(inclusive, d, 64);
            if (lane >= d)
                inclusive += v;
        }
        unsigned before = inclusive - sum;
        if (before < rank && rank <= inclusive) {
            unsigned pos = 255 - 4 * lane;
            unsigned need = rank - before;
            unsigned cnt = counts.w;
            if (need > cnt) {
                need -= cnt;
                --pos;
                cnt = counts.z;
            }
            if (need > cnt) {
                need -= cnt;
                --pos;
                cnt = counts.y;
            }
            if (need > cnt) {
                need -= cnt;
                --pos;
                cnt = counts.x;
            }
            selected = {pos, need, cnt};
        }
    }
    __syncthreads();
    Digit result = selected;
    __syncthreads();
    return result;
}

struct Pivot {
    unsigned floor;
    unsigned equal_quota;
    bool split;
};

template <int Bytes, int T, class Read>
__device__ Pivot select_prefix(int size, unsigned rank, Histogram& hist, Read read, bool high_ready) {
    unsigned floor = 0, mask = 0;
    if (!high_ready) {
        clear_bins<T>(hist.bins[0]);
        __syncthreads();
    }
    for (int pass = 0; pass < Bytes; ++pass) {
        int shift = (Bytes - 1 - pass) * 8;
        unsigned* bins = hist.bins[pass & 1];
        if (pass || !high_ready) {
            for (int i = threadIdx.x; i < size; i += T) {
                unsigned val = read(i);
                if ((val & mask) == floor)
                    atomicAdd(&bins[(val >> shift) & 255], 1u);
            }
        }
        if (pass + 1 < Bytes)
            clear_bins<T>(hist.bins[(pass + 1) & 1]);
        __syncthreads();
        Digit digit = choose_digit(bins, rank, hist.selected);
        floor |= digit.bin << shift;
        if (digit.rank == digit.population)
            return {floor, digit.rank, false};
        rank = digit.rank;
        mask |= 255u << shift;
    }
    return {floor, rank, true};
}

template <int T> __device__ Entry minimum_key(Entry value, Entry* waves) {
    for (int d = 32; d; d /= 2) {
        Entry other = __shfl_down(value, d, 64);
        value = value < other ? value : other;
    }
    if (!(threadIdx.x & 63))
        waves[threadIdx.x / 64] = value;
    __syncthreads();
    Entry result = waves[0];
    for (int i = 1; i < T / 64; ++i)
        result = result < waves[i] ? result : waves[i];
    __syncthreads();
    return result;
}

template <class Word, int T, class Read>
__device__ unsigned tie_floor(int count, Pivot pivot, Histogram& hist, Read read) {
    if (!pivot.split)
        return 0;
    // Zero is a reserved digit key: valid reverse columns are strictly positive.
    auto equal_col = [&](int i) {
        Entry e = read(i);
        return unsigned(e >> payload_bits) == pivot.floor ? unsigned(e >> 1) & column_mask : 0u;
    };
    return select_prefix<3, T>(count, pivot.equal_quota, hist, equal_col, false).floor;
}

template <class Word, int T>
__device__ Entry compact(Entry* keys, int kept, int k, Histogram& hist, unsigned* wave_totals, Entry* waves) {
    auto score = [&](int i) { return unsigned(keys[i] >> payload_bits); };
    Pivot pivot = select_prefix<sizeof(Word), T>(kept, k, hist, score, true);
    unsigned col = tie_floor<Word, T>(kept, pivot, hist, [&](int i) { return keys[i]; });
    Entry floor = (Entry(pivot.floor) << payload_bits) | (col << 1);
    int written = 0;
    Entry local_min = ~Entry(0);
    clear_bins<T>(hist.bins[0]);
    __syncthreads();
    for (int pos = 0; pos < kept; pos += T) {
        int i = pos + threadIdx.x;
        Entry e = i < kept ? keys[i] : 0;
        int keep = i < kept && e >= floor;
        int prefix, total;
        append_offset<T, true>(keep, prefix, total, wave_totals);
        __syncthreads();
        if (keep) {
            keys[written + prefix] = e;
            local_min = local_min < e ? local_min : e;
            atomicAdd(&hist.bins[0][e >> (payload_bits + 8 * (sizeof(Word) - 1))], 1u);
        }
        written += total;
        __syncthreads();
    }
    return minimum_key<T>(local_min, waves);
}

} // namespace topk_select_hcu
