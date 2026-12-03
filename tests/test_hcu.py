import pytest
import torch


pytestmark = pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="requires an HCU"
)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("index_type", [torch.int32, torch.int64])
@pytest.mark.parametrize("mode", ["values", "indices", "indices_only", "unsorted", "unsorted_only"])
def test_ragged_topk(dtype, index_type, mode):
    import deep_select

    if mode == "values" and dtype == torch.bfloat16:
        pytest.skip("value sorting is a float32 mode")
    k, width = 17, 1025
    lengths = [0, 1, k - 1, k, k + 1, width]
    offsets = [101, 102, -33, 104, 105, 2_110_000]
    generator = torch.Generator().manual_seed(13)
    x_cpu = torch.randint(-9, 10, (len(lengths), 1040), generator=generator).to(dtype)
    x_cpu[-1, 33] = float("inf")
    x_cpu[2, 3] = float("-inf")
    x = x_cpu.cuda()[:, :width]
    out = torch.full((len(lengths), 32), -91, dtype=index_type, device="cuda")
    values, indices = deep_select.topk(
        x, k, end=torch.tensor(lengths, dtype=torch.int32, device="cuda"),
        sorted=mode == "values", sorted_index=mode in ("indices", "indices_only"),
        indices_type=index_type, return_value=not mode.endswith("only"),
        output_idx=out[:, :k], output_idx_offset=torch.tensor(offsets, dtype=torch.int32, device="cuda"),
        value_oob_fill_value=37, idx_oob_fill_value=-32,
    )
    assert indices.data_ptr() == out.data_ptr()
    assert indices.dtype == index_type
    assert (values is None) == mode.endswith("only")
    assert out[:, k:].eq(-91).all().item()
    for row, (n, offset) in enumerate(zip(lengths, offsets)):
        count = min(n, k)
        row_indices = indices[row].cpu().long()
        cols = row_indices[:count] - offset
        assert (cols >= 0).all() and (cols < n).all()
        assert len(cols.unique()) == count
        gathered = x_cpu[row, cols]
        expected = x_cpu[row, :n].float().sort(descending=True).values[:count]
        assert torch.equal(gathered.float().sort(descending=True).values, expected)
        if mode == "values":
            assert torch.equal(gathered.float(), expected)
        if mode in ("indices", "indices_only"):
            assert torch.equal(cols, cols.sort().values)
        assert row_indices[count:].eq(-32).all()
        if values is not None:
            assert values.dtype == dtype
            assert torch.equal(values[row, :count].cpu(), gathered)
            assert values[row, count:].eq(37).all().item()


@pytest.mark.parametrize("k,width", [(1, 513), (512, 2051), (2048, 4099), (4095, 8193), (4096, 33)])
def test_cutoff_ties_and_padding(k, width):
    import deep_select

    x = torch.zeros((2, (width + 15) // 16 * 16), dtype=torch.bfloat16, device="cuda")
    x[:, 1::2] = -0.0
    x[:, width - 1] = 1
    _, idx = deep_select.topk(x[:, :width], k, sorted_index=True)
    count = min(k, width)
    expected = list(range(count - 1)) + [width - 1]
    assert idx[:, :count].tolist() == [expected, expected]
    assert idx[:, count:].eq(2147483647).all().item()


def test_nan_scope_and_current_stream():
    import deep_select

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.ones((3, 32), device="cuda")
        x[:, 3] = float("nan")
        end = torch.tensor([32, 3, 4], device="cuda", dtype=torch.int32)
        _, idx = deep_select.topk(x, 4, end=end, abort_when_nan_found=False, sorted_index=True)
    stream.synchronize()
    assert idx[0, 0].item() == 0x3F3F3F3F
    assert idx[1].tolist() == [0, 1, 2, 2147483647]
    assert idx[2].tolist() == [0, 1, 2, 3]
