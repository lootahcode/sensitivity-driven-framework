"""scripts/mistral_20261130.py (Mohammad, 2026-11-30): FP16 Mistral baseline, then a MOBO search for accuracy and vLLM
latency under limits taken from that baseline. The build and the search are stand-ins here."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

FP16 = {"downstream_acc_mean": 0.7, "vllm_decode_ms_per_token": 8.0, "predicted_weight_memory_gb": 14.0}


@pytest.fixture
def M(monkeypatch, small_cfg):
    root = Path(__file__).parents[1]
    monkeypatch.syspath_prepend(str(root))
    import main

    monkeypatch.setattr(main, "build_config", lambda: small_cfg.with_overrides({"eval.vllm_python": "stand-in"}))
    monkeypatch.setattr(main, "OUTPUT_ROOT", small_cfg.run.output_root)
    spec = importlib.util.spec_from_file_location("mistral_20261130", root / "scripts" / "mistral_20261130.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_limits_follow_the_fp16_numbers(M):
    lim = M.limits_from_baseline(FP16)
    assert lim["requirement.min_accuracy"] == pytest.approx(0.56)  # 20% below 0.7
    assert lim["requirement.target_latency_ms"] == 8.0
    assert lim["requirement.target_memory_gb"] == pytest.approx(7.0)
    with pytest.raises(ValueError, match="vllm_decode_ms_per_token"):
        M.limits_from_baseline({**FP16, "vllm_decode_ms_per_token": None})


def test_baseline_measures_the_uncompressed_point_and_writes_the_limits(M, monkeypatch):
    from sdf import search
    from sdf.search_space import NO_QUANT

    seen = {}

    def evaluate(ctx, point, **kw):
        seen.update(point=point, cfg=ctx.cfg)
        return {"metrics": FP16, "met": None, "dir": "x"}

    monkeypatch.setattr(search, "evaluate", evaluate)
    out = M.baseline()
    p, cfg = seen["point"], seen["cfg"]
    assert (p["stage1_method"], p["prune_ratio_aggressive"], p["stage3_method"]) == (NO_QUANT, 0.0, "none")
    assert cfg.model.name == "mistralai/Mistral-7B-v0.3" and cfg.stage0.profile_dtype == "bfloat16"
    assert cfg.eval.downstream_tasks == ["arc_easy", "piqa", "hellaswag", "winogrande"]
    assert cfg.eval.downstream_limit == 500 and cfg.requirement.min_accuracy is None  # as each try
    assert json.loads(out.read_text())["limits"]["requirement.target_memory_gb"] == pytest.approx(7.0)


def test_search_runs_mobo_on_accuracy_and_vllm_latency_under_the_limits(M, monkeypatch, tmp_path):
    from sdf import search

    b = tmp_path / "baseline.json"
    b.write_text(json.dumps({"metrics": FP16}))
    seen = {}
    monkeypatch.setattr(search, "run_search", lambda ctx, **kw: seen.setdefault("cfg", ctx.cfg))
    M.search("30", baseline_json=str(b))
    cfg = seen["cfg"]
    assert cfg.run.run_id == "20261130-colab-a100-mistral7b-v0.3-acc-lat-q500-b30"
    assert cfg.search.objectives == ["downstream_acc_mean", "vllm_decode_ms_per_token"]
    assert cfg.search.searchers == ["mobo"] and cfg.search.budget == 30
    assert cfg.search.stage1_methods == ["rtn", "gptq", "awq", "omniquant", "efficientqat"]
    assert cfg.search.extra_stage1 == []
    assert cfg.search.accuracy_try_limit == 500 and cfg.eval.downstream_limit is None  # final model: full sets
    assert cfg.search.latency_metric == "vllm_decode_ms_per_token"
    r = cfg.requirement
    assert (r.min_accuracy, r.target_latency_ms, r.target_memory_gb) == (pytest.approx(0.56), 8.0, pytest.approx(7.0))
    assert r.target_ppl is None and r.target_vllm_ppl is None


def test_baseline_point_fits_main_py_search_ranges(M, monkeypatch, small_cfg):
    """main.py narrows sensitive_threshold to [0.8, 0.9] while its own setting is 0.5: the point must still be valid."""
    import main
    from sdf import search

    monkeypatch.setattr(main, "build_config", lambda: small_cfg.with_overrides({
        "eval.vllm_python": "stand-in", "hyperparams.sensitive_threshold": 0.5,
        "search.ranges": {"sensitive_threshold": [0.8, 0.9], "prune_ratio_aggressive": [0.0, 0.3]}}))
    seen = {}

    def evaluate(ctx, point, **kw):
        seen["point"] = search.technique_space(ctx.cfg).validate(point)  # what the real evaluate does first
        return {"metrics": {**FP16, "vllm_decode_ms_per_token": None}, "dir": "x"}

    monkeypatch.setattr(search, "evaluate", evaluate)
    out = json.loads(M.baseline().read_text())
    assert seen["point"]["sensitive_threshold"] == 0.8
    assert out["limits"] is None and "vllm_decode_ms_per_token" in out["limits_error"]  # written, not lost
    assert out["metrics"]["downstream_acc_mean"] == 0.7


def test_baseline_uses_the_tries_questions_per_task(M, monkeypatch):
    from sdf import search

    seen = {}
    monkeypatch.setattr(search, "evaluate", lambda ctx, point, **kw: seen.setdefault("cfg", ctx.cfg) and
                        {"metrics": FP16, "dir": "x"})
    M.baseline()
    assert seen["cfg"].eval.downstream_limit == M.TRY_QUESTIONS == 500



def test_search_size_runs_mobo_on_accuracy_and_size_without_limits(M, monkeypatch):
    """Mohammad 2026-12-15: lowest size and highest accuracy, "no need to run with limits"."""
    from sdf import search

    seen = {}
    monkeypatch.setattr(search, "run_search", lambda ctx, **kw: seen.setdefault("cfg", ctx.cfg))
    M.search_size("40")
    cfg = seen["cfg"]
    assert cfg.run.run_id == "20261215-colab-a100-mistral7b-v0.3-acc-size-q500-b40"
    assert cfg.search.objectives == ["downstream_acc_mean", "predicted_weight_memory_gb"]
    assert cfg.search.searchers == ["mobo"] and cfg.search.budget == 40
    assert cfg.search.stage1_methods == ["rtn", "gptq", "awq", "omniquant", "efficientqat"]
    assert "none" in cfg.search.stage3_methods and "kvquant" in cfg.search.stage3_methods
    assert cfg.search.stage2_methods == ["unstructured_prune", "structured_prune", "no_prune"]
    assert cfg.search.accuracy_try_limit == 500 and cfg.eval.downstream_limit is None
    r = cfg.requirement
    assert (r.min_accuracy, r.target_latency_ms, r.target_memory_gb, r.target_ppl, r.target_vllm_ppl) == (None,) * 5
