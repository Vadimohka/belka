"""Offline inference only, using synthetic logits and explicit CPU attention."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from ops.nanochat_fork.nanochat import belka_attention as attention


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("write", [False, True])
@pytest.mark.parametrize("length,window", [
    (1, (-1, -1)), (1, (0, 0)), (1, (2, 0)), (3, (2, 1)), (3, (0, 0)),
])
def test_uniform_kv_is_one_bounded_sdpa_call(monkeypatch, causal, write, length, window):
    rng = torch.Generator().manual_seed(73)

    def inputs(heads, steps):
        return torch.randn(3, steps, heads, 4, generator=rng, dtype=torch.float64)

    q, kc, vc = inputs(4, length), inputs(2, 16), inputs(2, 16)
    k, v = (inputs(2, length), inputs(2, length)) if write else (None, None)
    positions = torch.full((3,), 10, dtype=torch.int32)
    expected_k, expected_v = kc.clone(), vc.clone()
    end = 10 + length if write else 10
    if write:
        expected_k[:, 10:end], expected_v[:, 10:end] = k, v

    # Independent reference over the full populated cache, without trimming.
    keys = expected_k[:, :end].transpose(1, 2).repeat_interleave(2, 1)
    values = expected_v[:, :end].transpose(1, 2).repeat_interleave(2, 1)
    distances = torch.arange(end).view(1, -1) - torch.arange(end - length, end).view(-1, 1)
    left, right = window
    allowed = torch.ones_like(distances, dtype=torch.bool)
    if left >= 0:
        allowed &= distances >= -left
    if right >= 0:
        allowed &= distances <= right
    if causal:
        allowed &= distances <= 0
    scores = (q.transpose(1, 2) @ keys.transpose(-2, -1)) / 2
    expected = (scores.masked_fill(~allowed, -torch.inf).softmax(-1) @ values).transpose(1, 2)

    original = attention.F.scaled_dot_product_attention
    calls = []

    def record(query, key, value, **kwargs):
        calls.append((query.size(0), key.size(2)))
        if length == 1:
            assert kwargs.get("attn_mask") is None
            assert not kwargs.get("is_causal", False)
        return original(query, key, value, **kwargs)

    monkeypatch.setattr(attention.F, "scaled_dot_product_attention", record)
    result = attention.fallback_with_kvcache(q, kc, vc, k, v, positions, causal, window)
    assert calls == [(3, end if left < 0 else length + left)]
    torch.testing.assert_close(result, expected, rtol=1e-12, atol=1e-12)
    assert torch.equal(kc, expected_k) and torch.equal(vc, expected_v)
    assert positions.tolist() == [10, 10, 10]


@pytest.mark.parametrize("bad", ["scalar", "matrix", "dtype", "window"])
def test_validate_inputs_before_cache_writes(bad):
    kc = torch.zeros(1, 8, 1, 4)
    vc = torch.zeros_like(kc)
    q = k = v = torch.ones(1, 1, 1, 4)
    positions = torch.tensor([2], dtype=torch.int32)
    window = (-1, -1)
    if bad == "scalar":
        positions = positions.squeeze()
    elif bad == "matrix":
        positions = positions.unsqueeze(0)
    elif bad == "dtype":
        q = q.long()
    else:
        window = (True, 1)
    with pytest.raises(ValueError):
        attention.fallback_with_kvcache(q, kc, vc, k, v, positions, window_size=window)
    assert not kc.any() and not vc.any()


@pytest.fixture(scope="module")
def engine():
    root = Path(__file__).resolve().parents[1]
    runtime = Path(os.environ.get("NANOCHAT_DIR", root / ".workspace/nanochat"))
    if not (runtime / "BELKA_RUNTIME_MANIFEST.json").is_file():
        if os.environ.get("BELKA_REQUIRE_RUNTIME_TESTS") == "1":
            pytest.fail("required patched runtime is absent")
        pytest.skip("requires a patched nanochat runtime")
    sys.path.insert(0, str(runtime))
    try:
        from nanochat import engine as native
        assert Path(native.__file__).resolve() == (runtime / "nanochat/engine.py").resolve()
        return native
    finally:
        sys.path.pop(0)


class Tokenizer:
    def encode_special(self, name):
        return {"<|python_start|>": 4, "<|python_end|>": 5,
                "<|output_start|>": 6, "<|output_end|>": 7, "<|assistant_end|>": 8}[name]

    def get_bos_token_id(self):
        return 9

    def decode(self, tokens):
        pytest.fail("the calculator received tokens after the row had terminated")


class TraceModel:
    config = SimpleNamespace(sequence_len=16, vocab_size=10, n_kv_head=1, n_embd=4, n_head=1, n_layer=1)

    def __init__(self):
        self.calls = []

    def get_device(self):
        return torch.device("cpu")

    def forward(self, ids, kv_cache):
        self.calls.append((ids.tolist(), kv_cache, kv_cache.get_pos()))
        kv_cache.advance(ids.size(1))
        logits = torch.full((*ids.shape, 10), -torch.inf)
        logits[..., :3] = torch.tensor([0.5, 1., -0.5])
        return logits


@pytest.mark.parametrize("batch,budget", [(1, 1), (1, 5), (3, 5), (3, 1)])
def test_decode_cache_lifetime_and_seeded_draws(engine, monkeypatch, batch, budget):
    model = TraceModel()
    allocations = []
    cache_type = engine.KVCache

    def allocate(**kwargs):
        allocations.append(kwargs["batch_size"])
        return cache_type(**kwargs)

    monkeypatch.setattr(engine, "KVCache", allocate)
    stream = engine.Engine(model, Tokenizer()).generate([3, 2], num_samples=batch,
                                                      max_tokens=budget, seed=19)
    columns = list(stream)
    assert allocations == ([1] if batch == 1 or budget == 1 else [1, batch])
    assert len(model.calls) == budget
    assert [pos for _, _, pos in model.calls] == [0] + list(range(2, budget + 1))
    if batch == 1:
        assert all(cache is model.calls[0][1] for _, cache, _ in model.calls)
    probabilities = torch.tensor([0.5, 1., -0.5] + [-torch.inf] * 7).expand(batch, -1).softmax(-1)
    rng = torch.Generator().manual_seed(19)
    assert columns == [(torch.multinomial(probabilities, 1, generator=rng).flatten().tolist(), [1] * batch)
                       for _ in range(budget)]


@pytest.mark.parametrize("terminal", [8, 9])
def test_finished_row_is_forced_and_cannot_restart_a_tool(engine, monkeypatch, terminal):
    model = TraceModel()
    draws = iter([[terminal, 1], [4, 2], [1, 1], [5, 8]])

    def sample(logits, *args, **kwargs):
        assert logits.shape == (2, 10)
        return torch.tensor(next(draws)).unsqueeze(1)

    monkeypatch.setattr(engine, "sample_next_token", sample)
    columns = list(engine.Engine(model, Tokenizer()).generate([3], num_samples=2, max_tokens=8))
    assert columns == [([terminal, 1], [1, 1]), ([terminal, 2], [0, 1]),
                       ([terminal, 1], [0, 1]), ([terminal, 8], [0, 1])]
    assert len(model.calls) == 4


def test_prompt_rejected_before_forward_and_zero_budget_is_empty(engine):
    model = TraceModel()
    runner = engine.Engine(model, Tokenizer())
    for bad in ([1, 10], [10**100], [True], [-1], []):
        with pytest.raises(ValueError):
            list(runner.generate(bad, max_tokens=1))
    assert list(runner.generate([1] * 16)) == []
    assert list(runner.generate([1], max_tokens=0)) == []
    assert not model.calls


def test_penalty_checks_do_not_synchronize_per_row(monkeypatch):
    from ops.nanochat_fork.nanochat import belka_sampling as sampling

    original = torch.Tensor.__bool__
    checks = []

    def record(tensor):
        checks.append(tensor.numel())
        return original(tensor)

    logits = torch.tensor([[2., 1.5, -2., -torch.inf]]).expand(32, -1)
    histories = [[0, 0, None], [1, 2], [None], [0, 3]] * 8
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "__bool__", record)
        result = sampling.sample_next_token(logits, torch.Generator(), temperature=0,
                                            repetition_penalty=2., generated_tokens=histories)
    assert result.flatten().tolist() == [1, 0, 0, 1] * 8
    assert len(checks) <= 2  # one logit check and one overflow check for the entire batch


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_penalty_matches_row_reference_and_preserves_rng(dtype):
    from ops.nanochat_fork.nanochat import belka_sampling as sampling

    logits = torch.tensor([[3., 1., -1., -2., -torch.inf]], dtype=dtype).expand(4, -1)
    original = logits.clone()
    histories = [[0, 1, None], [1, 0, 0], [1, 2, 4], []]
    expected = logits.clone().to(torch.float64 if dtype == torch.float64 else torch.float32)
    for row, history in enumerate(histories):
        for token in set(history[-2:]) - {None}:
            value = expected[row, token]
            expected[row, token] = value / 2 if value >= 0 else value * 2
    expected_rng = torch.Generator().manual_seed(7)
    actual_rng = torch.Generator().manual_seed(7)
    for _ in range(8):
        result = sampling.sample_next_token(logits, actual_rng, repetition_penalty=2.,
                                            repetition_window=2, generated_tokens=histories)
        assert torch.equal(result, torch.multinomial(expected.softmax(-1), 1, generator=expected_rng))
        assert torch.equal(actual_rng.get_state(), expected_rng.get_state())
    assert torch.equal(logits, original)
