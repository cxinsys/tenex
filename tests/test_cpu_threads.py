"""CPU budget and Apple Silicon initialization."""
import pytest
import torch

import tenex as tx
from tenex import _cpu_threads as policy


@pytest.mark.parametrize("value", [0, -1, True, None, 1.5, "4", "dynamic", 11])
def test_invalid_budget(value, monkeypatch):
    monkeypatch.setattr(policy, "_capacity", lambda: 10)
    with pytest.raises(ValueError, match="CPU threads"):
        tx.set_cpu_threads(value)


def test_budget_modes(monkeypatch):
    monkeypatch.setattr(policy, "_capacity", lambda: 10)
    monkeypatch.setattr(policy, "_performance_cores", lambda: 8)
    previous = torch.get_num_threads()
    try:
        assert tx.set_cpu_threads(3) == torch.get_num_threads() == 3
        assert tx.set_cpu_threads("auto") == torch.get_num_threads() == 8
        assert tx.set_cpu_threads() == torch.get_num_threads() == 10
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("initial,env,expected", [
    (8, None, [10]), (3, None, []), (8, "OMP_NUM_THREADS", []), (8, "MKL_NUM_THREADS", []),
])
def test_apple_startup(monkeypatch, initial, env, expected):
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.delenv(key, raising=False)
    if env:
        monkeypatch.setenv(env, str(initial))
    calls = []
    monkeypatch.setattr(policy, "_capacity", lambda: 10)
    monkeypatch.setattr(policy, "_performance_cores", lambda: 8)
    monkeypatch.setattr(torch, "get_num_threads", lambda: initial)
    monkeypatch.setattr(torch, "set_num_threads", calls.append)
    policy._initialize_cpu_threads()
    assert calls == expected
