"""Check the serial Apple benchmark with small inputs and deterministic timings."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tenex.inference.grn import GRN

pytestmark = pytest.mark.source_tree


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import benchmark_apple_routes
    return benchmark_apple_routes


def example():
    scores = SimpleNamespace(matrix=torch.zeros(3, 3), bins=torch.zeros(3, 6, dtype=torch.int32),
                             n_vars=3, kernel="CPU-Kernel")
    grn = GRN(pairs=torch.tensor([[0, 1], [2, 0]]), edge_scores=torch.tensor([0.2, 0.3]))
    return SimpleNamespace(scores=scores, grn=grn, pre_trim_grn=grn)


def test_checks_small_score_changes_and_edges(bench):
    left, right = example(), example()
    right.scores.matrix[1, 0] = 1e-7
    right.grn.pairs[1, 0] = 1
    result = bench.compare(left, right, True)
    assert result["grn"]["shared"] == 1 and not result["grn"]["same_edges"]
    assert result["max_abs"]["matrix"] == pytest.approx(1e-7)
    with pytest.raises(AssertionError, match="matrix"):
        bench.compare(left, right, False)
    right.scores.matrix.zero_()
    with pytest.raises(AssertionError, match="edges"):
        bench.compare(left, right, False)
    right.scores.bins[0, 0] = 1
    with pytest.raises(AssertionError, match="bins"):
        bench.compare(left, right, True)


def test_excludes_warmup_and_rotates(bench, monkeypatch, capsys):
    durations = iter([90, 80, 1, 2, 4, 3])
    monkeypatch.setattr(bench, "run", lambda *_: (example(), {"total_s": next(durations)}))
    monkeypatch.setattr(bench, "compare", lambda *_: {})
    choices = [bench.Route(name, None, "cpu") for name in ("cpu", "cpu_native")]
    bench.benchmark("sample", SimpleNamespace(n_vars=3, n_samples=6), "histogram", choices, 2)
    *rows, summary = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["route"] for row in rows] == ["cpu", "cpu_native"] * 2 + ["cpu_native", "cpu"]
    assert summary["median"] == {"cpu": {"total_s": 2}, "cpu_native": {"total_s": 3}}


def test_model_override_is_scoped(bench):
    original = bench.coreml_binary._model
    model = SimpleNamespace(predict=lambda value: value)

    def estimator(data, device):
        return bench.coreml_binary._model().predict(data)

    route = bench.Route("control", estimator, "cpu", model)
    result, timing = bench.run(123, route, lambda scores, **kwargs: scores)
    assert result == 123 and timing["calls"] == 1
    assert 0 <= timing["predict_s"] <= timing["te_s"] <= timing["total_s"]
    assert bench.coreml_binary._model is original
    route.estimator = lambda *args, **kwargs: None
    with pytest.raises(AssertionError, match="Missing Core ML predictions"):
        bench.run(123, route, lambda scores, **kwargs: scores)
    assert bench.coreml_binary._model is original
