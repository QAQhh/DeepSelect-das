#include "kernel.h"
#include <hipcub/block/block_scan.hpp>

#include "streaming.cuh"

namespace topk_select_hcu {

template <class Word, class Index>
__global__ void topk_kernel(TopkSelectArgs args) {
    using Scan = hipcub::BlockScan<uint64_t, threads>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ unsigned hist[256], threshold, remaining, has_nan;
    __shared__ int selected[4096];
    const int row = blockIdx.x, tid = threadIdx.x;
    const int n = args.end_ptr ? min(int(args.vocab_size), max(0, args.end_ptr[row])) : args.vocab_size;
    const auto* x = static_cast<const Word*>(args.input);
    if (n) x += row * args.stride_input_batch;
    auto* idx = static_cast<Index*>(args.output_index) + row * args.stride_output_index_batch;
    int count = min(int(args.topk), n);

    if (n <= args.topk) {
        for (int j = tid; j < n; j += threads) selected[j] = j;
    } else {
        if (!tid) {
            threshold = has_nan = 0;
            remaining = args.topk;
        }
        __syncthreads();
        unsigned mask = 0;
        for (int shift = 8 * (sizeof(Word) - 1); shift >= 0; shift -= 8) {
            hist[tid] = 0;
            __syncthreads();
            for (int j = tid; j < n; j += threads) {
                const Word bits = x[j];
                constexpr unsigned inf = sizeof(Word) == 2 ? 0x7f80u : 0x7f800000u;
                constexpr unsigned magnitude_mask = sizeof(Word) == 2 ? 0x7fffu : 0x7fffffffu;
                if (!mask && (bits & magnitude_mask) > inf) atomicExch(&has_nan, 1u);
                unsigned key = order_key(bits);
                if ((key & mask) == threshold) atomicAdd(&hist[(key >> shift) & 255], 1u);
            }
            __syncthreads();
            if (has_nan) {
                if (args.abort_when_nan_found) __builtin_trap();
                if (!tid) idx[0] = 0x3f3f3f3f;
                return;
            }
            if (!tid) {
                for (int digit = 255; digit >= 0; --digit) {
                    if (remaining <= hist[digit]) {
                        threshold |= unsigned(digit) << shift;
                        break;
                    }
                    remaining -= hist[digit];
                }
            }
            mask |= 255u << shift;
            __syncthreads();
        }

        // Scan both populations in input order so ties at the cutoff are deterministic.
        uint64_t base = 0;
        for (int start = 0; start < n; start += threads) {
            int j = start + tid;
            unsigned key = j < n ? order_key(x[j]) : 0;
            bool greater = j < n && key > threshold;
            bool equal = j < n && key == threshold;
            uint64_t tag = (uint64_t(greater) << 32) | uint64_t(equal);
            uint64_t offset, total;
            Scan(scan).ExclusiveSum(tag, offset, total);
            offset += base;
            if (greater) selected[offset >> 32] = j;
            if (equal && uint32_t(offset) < remaining)
                selected[args.topk - remaining + uint32_t(offset)] = j;
            base += total;
            __syncthreads();
        }
    }

    if ((args.sorted_index && n > args.topk) || args.sorted_value) {
        int span = 1;
        while (span < count) span *= 2;
        for (int j = count + tid; j < span; j += threads) selected[j] = -1;
        __syncthreads();
        for (int size = 2; size <= span; size *= 2) {
            for (int stride = size / 2; stride; stride /= 2) {
                for (int j = tid; j < span / 2; j += threads) {
                    int left = 2 * j - (j & (stride - 1)), right = left + stride;
                    int u = selected[left], v = selected[right];
                    bool swap = v >= 0 && (u < 0 || v < u);
                    if (args.sorted_value && u >= 0 && v >= 0) {
                        unsigned ku = order_key(x[u]), kv = order_key(x[v]);
                        swap = kv > ku || (kv == ku && v < u);
                    }
                    if (swap != bool(left & size)) {
                        selected[left] = v;
                        selected[right] = u;
                    }
                }
                __syncthreads();
            }
        }
    }
    __syncthreads();
    const Word fill = sizeof(Word) == 2 ? args.value_oob_fill_bits : __float_as_uint(args.value_oob_fill_value);
    const int offset = args.output_idx_offset ? args.output_idx_offset[row] : 0;
    for (int j = tid; j < args.topk; j += threads) {
        int col = j < count ? selected[j] : -1;
        idx[j] = col >= 0 ? Index(int64_t(col) + offset) : Index(args.idx_oob_fill_value);
        if (args.output_value)
            static_cast<Word*>(args.output_value)[row * args.stride_output_value_batch + j] =
                col >= 0 ? x[col] : fill;
    }
}

template <class Word, class Index>
void launch(const TopkSelectArgs& args, Entry* partials, int parts) {
    if (parts) {
        if (args.topk <= 128) launch_streaming<Word, Index, 2>(args, partials, parts);
        else if (args.topk <= 512) launch_streaming<Word, Index, 4>(args, partials, parts);
        else if (args.topk <= 1024) launch_streaming<Word, Index, 8>(args, partials, parts);
        else if (args.topk <= 2048) launch_streaming<Word, Index, 16>(args, partials, parts);
        else launch_streaming<Word, Index, 32>(args, partials, parts);
        return;
    }
    hipLaunchKernelGGL((topk_kernel<Word, Index>), dim3(args.batch_size), dim3(threads), 0, args.stream, args);
}

void run_topk_select_kernel(const TopkSelectArgs& args, bool bf16, bool index64, uint64_t* partials, int parts) {
    if (bf16) {
        if (index64) launch<uint16_t, int64_t>(args, partials, parts);
        else launch<uint16_t, int32_t>(args, partials, parts);
    } else {
        if (index64) launch<uint32_t, int64_t>(args, partials, parts);
        else launch<uint32_t, int32_t>(args, partials, parts);
    }
}
}  // namespace topk_select_hcu
