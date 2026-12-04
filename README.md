# DeepSelect

DeepSelect is a high performance implementation of the TopK kernel used in DeepSeek Sparse Attention (DSA) (which is used in DeepSeek V3.2, DeepSeek V4, and DeepSeek V4.1 models) and the sampler. It supports NVIDIA CUDA and Huawei Ascend platforms, and achieves 2 ~ 20x speedup compared to vanilla `torch.topk`.

DeepSelect 是为 DeepSeek 稀疏注意力（DeepSeek Sparse Attention, DSA）和采样器（Sampler）定制的高性能 TopK 算子，支持 NVIDIA CUDA 平台与华为昇腾（Ascend）平台。与原生 `torch.topk` 相比，它可实现 2～20 倍的加速。

This repository also provides an [HCU backend](#hcu) for gfx936 and gfx938 with the same Python API.

本仓库还提供适用于 gfx936 和 gfx938 的 [HCU 后端](#hcu)，沿用相同的 Python 接口。

## HYGON Contributions

Modified by Hygon Information Technology Co., Ltd.

This fork is based on [DeepSelect](https://github.com/deepseek-ai/DeepSelect), branch `main`,
at commit [`e90f113014a2b8ad49082ecc4829c4511b1e9c13`](https://github.com/deepseek-ai/DeepSelect/commit/e90f113014a2b8ad49082ecc4829c4511b1e9c13).
The upstream project is distributed under the [MIT License](LICENSE).

The HCU integration adds backend selection to the TopK dispatcher, HIP stream
and device handling, wheel builds for gfx936 and gfx938, and HCU detection in
the test harness.

## News

- 2026.11.26: We've released DeepSelect v1.1.0: Add `float32` TopK on Huawei Ascend NPU
- 2026.09.30: We've released TopK kernels for Huawei Ascend NPU
- 2026.09.10: We've released a brief analysis of the algorithm and its implementation: [English](docs/DeepSelect-deep-dive.md) | [中文](docs/DeepSelect-deep-dive.zh.md)
- 2026.09.10: We've released DeepSelect v1.0.0

## Supported Cases

TopK workloads vary widely, and the fastest algorithm & implementation highly depends on the input dtype, `batch_size`, `vocab_size`, and `topk`. This repository only focuses on the following cases:

### Lightning Indexer Scenario

This scenario covers:
- Input dtype: `torch.bfloat16`
- `batch_size`: $1 \sim +\infty$ (both large and small batch sizes are optimized)
- `vocab_size`: $1 \sim +\infty$ (both large and small vocabularies are optimized)
- `topk`: small (must be $\le 4096$; larger values are not supported), mainly optimized for `topk=512` (i.e., DeepSeek V4's `topk`)

Recommendations:
- Disable `sorted_index` unless the output has to be ordered by index; enabling it costs performance.
- Set `return_value=False` when the values are not needed. This skips the value output and is faster.

### Sampling Scenario

This scenario covers:
- Input dtype: `torch.float32`
- `batch_size`: $1 \sim +\infty$
- `vocab_size`: around 128K
- `topk`: small (must be $\le 4096$; larger values are not supported). Very small values of `topk` (16, 32 or 64), as used when dumping topk logits, have their own optimized tier.

On Ascend, `torch.bfloat16` input supports `torch.int32` indices and no sorting by value; `torch.float32` input additionally supports `torch.int64` indices and `sorted=True`.

## Performance

Measured with the benchmark in [`tests/test.py`](tests/test.py)
(`python3 tests/test.py --perf-only`), which reports the ratio against `torch.topk`
on the same input. The metric is effective memory bandwidth: TopK does no
floating-point math, so a FLOP rate would not be meaningful here.

### Lightning Indexer Scenario (CUDA)

bfloat16, `topk = 512`, one subplot per batch size.

![DeepSelect vs torch.topk, bfloat16 Lightning Indexer, CUDA](assets/perf_bf16_cuda.png)

### Lightning Indexer Scenario (Ascend)

bfloat16, `topk = 512`, one subplot per batch size.

![DeepSelect vs torch.topk, bfloat16 Lightning Indexer, Ascend](assets/perf_bf16_ascend.png)

### Sampling Scenario (CUDA)

float32, `vocab_size = 129280`, `topk = 512`.

![DeepSelect vs torch.topk, float32 Sampling, CUDA](assets/perf_fp32_cuda.png)

### Sampling Scenario (Ascend)

float32, `vocab_size = 129280`, `topk = 512`.

![DeepSelect vs torch.topk, float32 Sampling, Ascend](assets/perf_fp32_ascend.png)

## Installation

```bash
git clone https://github.com/deepseek-ai/DeepSelect.git
cd DeepSelect
git submodule update --init --recursive
pip install -v .
```

### HCU

The HCU backend supports BF16 indexer scores and FP32 sampler scores on
HIP-enabled PyTorch. The streaming kernel lives in
[`topk_select_hcu.cu`](csrc/hcu_kernels/topk_select_hcu.cu). Its selection and
output contracts follow the CUDA BF16, FP32 and cluster implementations.

| CUDA optimization | HCU implementation |
| --- | --- |
| Permuted tile traversal and a running cutoff | Visit the tail early and permute full tiles to establish the cutoff. Keep candidates in LDS and compact them in place. Small initial windows stay in column order. |
| TMA prefetch, circular buffers and shared-memory swizzle | Load aligned 128-bit vectors through a subset of the workgroup, prefetch ahead in registers, and publish to rotating XOR-swizzled LDS slots. Masked loads handle unaligned tails. This software pipeline uses wave/workgroup synchronization. |
| Packed BF16 comparisons and FP32 bitwise ranking | Use ordered score bits, two-lane BF16 comparisons and wave64 ballots, shuffles and population counts. Preserve original column order at a tied cutoff and preserve signed zero in returned values. |
| Streaming histogram and radix reconstruction | Accumulate the high digit while appending survivors, then refine 8 bits per pass. Wave64 scans the 256 bins. BF16 takes up to two score digits and FP32 up to four, with early exit for exact bucket counts. Refine column bits only at a split score. Short dense large-K rows can use direct radix selection. |
| Parallel long-row cluster with staged score/index publication | Split rows among workgroups. Publish compact score and column planes separately in device memory. The last score publisher selects the pivot. The last completion of both the pivot and the columns emits the row. Device-scope atomics and fences replace DSM and cluster barriers without spinning or launching a second selection kernel. |
| Local-memory reuse and output ordering | Reuse dynamic LDS across selection and the requested epilogue. Restore index order from contiguous runs within tiles. FP32 value ordering uses hipCUB block radix sort with retained column tie breaks. Vector stores handle indices, optional values and fill. |
| Shape and occupancy specialization | Dispatch on score/index type, K tier, number of rows and device CU count. Short rows bypass selection. Workgroup size and buffering depth target wave64. |

CUDA PTX instructions, TMA transaction barriers and cache eviction policies are
architecture-specific. HCU uses HIP atomics, wave intrinsics and compiler
non-temporal load/store hints. The two architectures have different cache
behavior and instruction costs. For a split row the scratch payload is
`parts * K * (sizeof(score) + 4)` bytes plus one 24-byte state per row.

Build as the checkout owner. On HIP-enabled PyTorch this command puts a wheel
with both gfx936 and gfx938 device images in `dist/`.

```bash
python setup.py bdist_wheel
```

Install the new wheel by its exact filename and run the HCU tests:

```bash
repo_dir="$PWD"
(cd /tmp && python3 -m pytest --import-mode=importlib "$repo_dir/tests/test_hcu.py")
```

Run the tests against the installed wheel from outside the source tree, or
build the extension in place for source-tree development. HCU input and output
row strides are aligned to 32 bytes. Both index dtypes, per-row lengths and
offsets, index sorting, and indices-only output are supported. Value sorting
requires FP32. NaN reporting follows the CUDA convention for short rows and
the first output index. Performance measurements above are specific to their listed platforms.

## Usage

```python
import torch
import deep_select

# input: (batch_size, vocab_size), torch.bfloat16 or torch.float32.
# Its row stride must be a multiple of `deep_select.get_stride_requirement()[0]` bytes, and its last dimension must be contiguous.
batch_size, vocab_size, topk = 4, 204800, 1024

x = torch.randn(batch_size, vocab_size, dtype=torch.bfloat16, device="cuda")

values, indices = deep_select.topk(
    x,
    topk,
    sorted=False,              # sort the result by values in descending order (only supported for float32 input)
    sorted_index=True,         # return each row's indices in ascending order
    indices_type=torch.int32,  # torch.int32 or torch.int64 (Ascend: int32 only for bfloat16 input)
    return_value=True,         # False skips the value output (~10% faster)
)
# values:  (batch_size, topk) of x.dtype
# indices: (batch_size, topk) of indices_type
```

The row stride of the input tensor (`x`) must be aligned to `deep_select.get_stride_requirement()[0]` bytes. For unaligned inputs, padding is necessary.

Both outputs are allocated by the call, and their strides are aligned to `deep_select.get_stride_requirement()[1]` bytes (so they may be non-contiguous). Pass `output_idx=` to write indices into a buffer you own, and that buffer must satisfy the same stride requirement.

For the full signature, see [`deep_select/interface.py`](deep_select/interface.py).

### Variable-length rows

`end` sets a per-row upper bound (exclusive). Rows shorter than `topk` are padded with
`value_oob_fill_value` / `idx_oob_fill_value`:

```python
batch_size, vocab_size = 2, 129280   # 129280 is a multiple of 256, so float32 is fine
x = torch.randn(batch_size, vocab_size, dtype=torch.float32, device="cuda")

end = torch.tensor([129280, 100000], dtype=torch.int32, device="cuda")  # (batch_size,)
values, indices = deep_select.topk(x, 1000, end=end, sorted=True,
                                   indices_type=torch.int64)
```

### NaN handling

NaN checking is always on. With the default `abort_when_nan_found=True` the kernel invokes `trap()` and aborts. For the CUDA implementation, rows whose length is `<= topk` are never NaN-checked.

## Citation

```text
@misc{deepselect2026,
    title={DeepSelect: High-Performance TopK Kernels for DeepSeek Sparse Attention and Sampling},
    author={Yi Qian and Shengyu Liu and Yichen Li},
    year={2026},
    publisher = {GitHub},
    howpublished = {\url{https://github.com/deepseek-ai/DeepSelect}},
}
```
