"""off_gpu (Colab, 2026-11-30): the model leaves the graphics card while vLLM or llama.cpp runs, and comes back."""

import types

import pytest
import torch
from torch import nn

from sdf.eval import worker


def test_a_cpu_model_is_left_alone():
    m = nn.Linear(2, 2)
    with worker.off_gpu(m):
        assert m.weight.device.type == "cpu"
    assert m.weight.device.type == "cpu"


class _OnCuda(nn.Module):
    """Reports a cuda device and records where it is moved (no graphics card needed)."""

    def __init__(self):
        super().__init__()
        self.moves = []

    def parameters(self, recurse=True):
        return iter([types.SimpleNamespace(device=torch.device("cuda", 0))])

    def to(self, device):
        self.moves.append(str(device))
        return self


@pytest.mark.parametrize("fail", [False, True])
def test_a_cuda_model_goes_to_cpu_and_back_even_on_failure(monkeypatch, fail):
    freed = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: freed.append(True))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 0)
    m = _OnCuda()
    with pytest.raises(RuntimeError) if fail else _nothing():
        with worker.off_gpu(m):
            assert m.moves == ["cpu"] and freed == [True]
            if fail:
                raise RuntimeError("worker failed")
    assert m.moves == ["cpu", "cuda:0"]


class _nothing:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a graphics card")
def test_a_real_model_gives_the_same_output_after_the_round_trip(tiny_llama):
    """Weights, buffers (rotary) and tied embeddings survive CPU and back (run in the GPU suite)."""
    m = tiny_llama.to("cuda").eval()
    m.config.tie_word_embeddings = True
    m.tie_weights()
    ids = torch.arange(10, device="cuda")[None]
    with torch.no_grad():
        before = m(ids).logits
    with worker.off_gpu(m):
        assert all(p.device.type == "cpu" for p in m.parameters())
    assert all(p.device.type == "cuda" for p in m.parameters())
    assert m.lm_head.weight is m.model.embed_tokens.weight
    with torch.no_grad():
        assert torch.equal(m(ids).logits, before)


def test_moving_back_retries_while_the_other_program_still_holds_the_card(monkeypatch):
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 0)
    monkeypatch.setattr(worker.time, "sleep", lambda s: None)
    m = _OnCuda()
    fails = iter([True, True, False])
    real_to = m.to

    def to(device):
        if str(device) != "cpu" and next(fails):
            raise torch.OutOfMemoryError("busy")
        return real_to(device)

    m.to = to
    with worker.off_gpu(m):
        pass
    assert m.moves == ["cpu", "cuda:0"]  # the third move back worked
