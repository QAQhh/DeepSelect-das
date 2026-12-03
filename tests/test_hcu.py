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


@pytest.mark.parametrize("k", [1, 128, 129, 255, 256, 257, 512, 513, 1024, 1025, 2048, 4095, 4096])
@pytest.mark.parametrize("dtype,idx_type,mode", [
    (torch.bfloat16, torch.int32, "indices"),
    (torch.float32, torch.int64, "values"),
    (torch.float32, torch.int32, "unsorted"),
])
def test_partitioned_selection(k, dtype, idx_type, mode):
    import deep_select

    width = 65553
    lengths = [0, k - 1, k, k + 1, width]
    offsets = [-12, 500, 0, -77, 100000]
    generator = torch.Generator().manual_seed(682)
    x = torch.randint(-9, 10, (len(lengths), 65568), generator=generator).to(dtype)
    x[:, ::47] = -0.0
    x[:, ::199] = float("-inf")
    x[:, width - 2] = float("inf")
    device_x = x.cuda()[:, :width]
    padded = torch.full((len(lengths), (k + 31) // 16 * 16), -998, dtype=idx_type, device="cuda")
    values, idx = deep_select.topk(
        device_x, k, sorted=mode == "values", sorted_index=mode == "indices",
        return_value=mode != "unsorted", indices_type=idx_type, output_idx=padded[:, :k],
        end=torch.tensor(lengths, dtype=torch.int32, device="cuda"),
        output_idx_offset=torch.tensor(offsets, dtype=torch.int32, device="cuda"),
        idx_oob_fill_value=-999, value_oob_fill_value=31,
    )
    assert padded[:, k:].eq(-998).all().item()
    assert idx.data_ptr() == padded.data_ptr()
    for row, n in enumerate(lengths):
        count = min(k, n)
        cols = idx[row, :count].cpu().long() - offsets[row]
        ref = torch.argsort(x[row, :n].float(), descending=True, stable=True)[:count]
        if mode == "values":
            assert torch.equal(cols, ref)
        elif mode == "indices":
            assert torch.equal(cols, ref.sort().values)
        else:
            assert torch.equal(cols.sort().values, ref.sort().values)
        assert idx[row, count:].eq(-999).all().item()
        if values is not None:
            bits = torch.int16 if dtype == torch.bfloat16 else torch.int32
            assert torch.equal(values[row, :count].cpu().view(bits), x[row, cols].view(bits))
            assert values[row, count:].eq(31).all().item()


@pytest.mark.parametrize("k", [257, 2048])
def test_partitioned_graph_replay(k):
    import deep_select

    width = 65552
    x = torch.zeros((3, width), device="cuda")
    end = torch.full((3,), width, dtype=torch.int32, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _, idx = deep_select.topk(x, k, end=end, sorted_index=True, abort_when_nan_found=False)
    for high in (width - 1, 4095):
        x.zero_()
        x[:, high] = 1
        x[1:, width - 2] = float("nan")
        end[1] = width - 2
        graph.replay()
        assert idx[0].tolist() == list(range(k - 1)) + [high]
        expected = list(range(k)) if high >= width - 2 else list(range(k - 1)) + [high]
        assert idx[1].tolist() == expected
        assert idx[2, 0].item() == 0x3f3f3f3f


@pytest.mark.parametrize("rows,width,k", [(2, 870503, 2048), (17, 131077, 512), (32, 131077, 2048)])
def test_permuted_tiles_and_unaligned_input(rows, width, k):
    import deep_select

    stride = (width + 17) // 16 * 16
    row = torch.arange(stride, dtype=torch.float32)
    x = torch.stack([row if i % 2 == 0 else -row for i in range(rows)]).bfloat16()
    x[:, ::5] = -0.0
    x[:, ::11] = 0.0
    end = torch.tensor([width - i * 19 for i in range(rows)], dtype=torch.int32)
    values, idx = deep_select.topk(x.cuda()[:, 1:width + 1], k, end=end.cuda(), sorted_index=True)
    for i, length in enumerate(end.tolist()):
        valid = x[i, 1:length + 1]
        ref = torch.argsort(valid.float(), descending=True, stable=True)[:k].sort().values
        assert torch.equal(idx[i].cpu(), ref)
        assert torch.equal(values[i].cpu().view(torch.int16), valid[ref].view(torch.int16))
