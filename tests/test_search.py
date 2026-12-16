"""The settings search (sdf.search): the space, one chained evaluation, the searchers and the report."""

import copy
import json
import random
from pathlib import Path

import openpyxl
import pytest
import torch

from sdf import search
from sdf.eval import vllm_backend
from sdf.run import start_run
from sdf.search import (FAILED, Recorder, _decode, _rank_key, _sample, evaluate, hypervolume, pareto, run_mfbo, run_mobo,
                        run_nsga3, run_search, technique_space, violation)
from sdf.search_space import SEARCH_SPACE
from sdf.stage0.planner import require_bits_only
from sdf.stages import runner
from sdf.stages.runner import stage1_row
from conftest import fake_texts

HF = ["ppl_val", "decode_ms_per_token_mean"]  # no vLLM in tests


@pytest.fixture
def cfg(small_cfg):
    return small_cfg.with_overrides({"requirement.target_memory_gb": 1.0, "search.objectives": HF,
                                     "search.stage1_methods": ["rtn_with_rtn_act"],
                                     "search.stage2_methods": ["unstructured_prune", "structured_prune"],
                                     "search.stage3_methods": ["rtn_kv", "h2o"]})


def _kw(tiny_llama, tokenizer):
    return dict(model_factory=lambda: copy.deepcopy(tiny_llama), tokenizer=tokenizer, text_loader=fake_texts)


def _point(cfg, **over):
    return technique_space(cfg).make({"calib_samples": 16, "prune_ratio_aggressive": 0.4, **over})


def test_technique_space_adds_a_technique_per_stage(cfg):
    space = technique_space(cfg)
    assert [p.name for p in space.params][: len(SEARCH_SPACE.params)] == [p.name for p in SEARCH_SPACE.params]
    p = _point(cfg)
    assert p["stage2_method"] == "unstructured_prune" and "stage1_plan" not in p  # Stage 1 always follows the joint plan
    with pytest.raises(ValueError, match="stage3_method"):
        space.validate({**p, "stage3_method": "gptq"})
    rng = random.Random(0)
    for _ in range(20):
        space.validate(_sample(space, rng))
    # [0, 1] vectors decode to valid points; the ends map to the first and last choice or the range ends
    lo, hi = _decode(space, [0.0] * len(space.params)), _decode(space, [1.0] * len(space.params))
    assert space.validate(lo) and space.validate(hi)
    assert lo["stage3_method"] == "rtn_kv" and hi["stage3_method"] == "h2o"
    assert lo["sensitive_threshold"] == 0.1 and hi["sensitive_threshold"] == 0.9


def _t(values, met=True, full=True, point=None, searcher="a"):
    return {"values": values, "met": met, "full": full, "point": point or {"v": values}, "searcher": searcher,
            "cost": 1.0}


def test_pareto_and_hypervolume_use_only_met_full_trials():
    ts = [_t([10, 5]), _t([12, 3]), _t([11, 6]),  # [11, 6] is beaten by [10, 5]
          _t([1, 1], met=False), _t([2, 2], full=False), _t([10, 5], point={"v": [10, 5]}, searcher="b")]
    assert [t["values"] for t in pareto(ts)] == [[10, 5], [12, 3]]  # the repeat of [10, 5] once
    # area dominated up to (20, 10): [10..20]x[5..10] + [12..20]x[3..5] = 50 + 16
    assert hypervolume(ts, [20, 10]) == pytest.approx(66)
    assert hypervolume([_t([1, 1], met=False)], [20, 10]) == 0
    assert violation({"met": False, "shortfall": {"target_memory_gb": 0.25}}) == 0.25
    assert violation({"met": True, "shortfall": {}}) == 0


def test_evaluate_builds_the_chained_model_and_caches_it(cfg, tiny_llama, tokenizer):
    ctx = start_run(cfg)
    kw = _kw(tiny_llama, tokenizer)
    r = evaluate(ctx, _point(cfg, stage2_method="structured_prune", stage3_method="h2o"), **kw)
    assert "error" not in r, r
    m = r["metrics"]
    assert m["ppl_val"] > 1 and m["avg_activation_bits"] < 16 and m["decoder_weights_removed"] > 0
    assert m["predicted_weight_memory_gb"] < 1.0 and r["met"]  # the toy model is far below 1 GB
    rows = json.loads((ctx.run_dir / "search" / "points" / Path(r["dir"]).name / "stage_3" /
                       "results.json").read_text())["rows"]
    assert {x["variant"] for x in rows} == {"fp16", "framework"}  # Our method only
    assert next(x for x in rows if x["variant"] == "framework")["info"]["built_on"] == "structured_prune"
    # cached: the same point is not built again, a different one is
    again = evaluate(ctx, _point(cfg, stage2_method="structured_prune", stage3_method="h2o"), **kw)
    assert again["cached"] and not r["cached"] and {**again, "cached": False} == r
    other = evaluate(ctx, _point(cfg, stage3_method="rtn_kv"), **kw)
    assert other["dir"] != r["dir"]
    # fewer windows (MFBO's rough rung) is its own entry
    rough = evaluate(ctx, _point(cfg, stage2_method="structured_prune", stage3_method="h2o"), max_windows=2, **kw)
    assert rough["dir"] != r["dir"] and rough["metrics"]["ppl_val"] != m["ppl_val"]


def test_bits_can_follow_the_threshold_instead_of_the_joint_plan(cfg, tiny_llama, tokenizer, monkeypatch):
    # Mohammad, 2026-10-27, chose "Both": the 4/8 search with each layer's bits from the threshold (the joint plan
    # kept every try above standard 4-bit size), in the high-threshold, light-pruning corner
    rows = []
    monkeypatch.setattr(runner, "stage1_row", lambda name: rows.append(name) or stage1_row(name))
    joint, plain = start_run(cfg), start_run(cfg.with_overrides({"search.joint_plan": False}))
    a = evaluate(joint, _point(cfg), **_kw(tiny_llama, tokenizer))
    assert "rtn_with_rtn_act_joint" in rows
    rows.clear()
    b = evaluate(plain, _point(cfg), **_kw(tiny_llama, tokenizer))
    assert "error" not in b and rows and "rtn_with_rtn_act_joint" not in rows  # the threshold plan's row only
    assert b["metrics"]["predicted_weight_memory_gb"] != a["metrics"]["predicted_weight_memory_gb"]
    assert search.TriedLog.combination(plain, _point(cfg), 6) != search.TriedLog.combination(joint, _point(cfg), 6)
    log = search.TriedLog(search.tried_path(joint), "old")  # a joint-plan row from an earlier run
    log.add(joint, "mobo", {"n": 1, "point": _point(cfg), "windows": 6, "over_limit": False, "ok": True, "met": True,
                            "metrics": a["metrics"]}, a)
    assert search.TriedLog(search.tried_path(plain), "new").get(plain, _point(cfg), 6) is None  # never reused
    assert search.TriedLog(search.tried_path(joint), "new").get(joint, _point(cfg), 6) is not None
    space = technique_space(cfg.with_overrides({"search.ranges": {"sensitive_threshold": [0.8, 0.9]}}))
    assert space.make({"sensitive_threshold": 0.85})["sensitive_threshold"] == 0.85
    with pytest.raises(ValueError):
        space.make({"sensitive_threshold": 0.5})  # outside the narrowed range
    for bad in ({"sensitive_threshold": [0.5, 0.95]}, {"calib_samples": [16, 32]}, {"nope": [0, 1]},
                {"sensitive_threshold": [0.8]}, {"sensitive_threshold": ["a", "b"]}):
        with pytest.raises(ValueError, match="search.ranges"):
            technique_space(cfg.with_overrides({"search.ranges": bad}))


def test_the_search_can_pick_a_low_threshold_for_3_bit_layers(cfg, tiny_llama, tokenizer):
    # Mohammad, 2026-10-27, chose "Both": a 3-bit option for the least sensitive layers, next to the 4/8 search
    base = cfg.with_overrides({"search.joint_plan": False, "stage0.guard_top_k": 0})
    off, on = start_run(base), start_run(base.with_overrides({"search.low_threshold_max": 0.4}))
    assert "low_threshold" not in technique_space(base).make()  # off: the points of earlier runs stay the same
    assert "low_threshold" not in search.point_key(off, base, _point(base), [])["stage0"]  # and so do their keys
    p = _point(on.cfg, sensitive_threshold=0.5, low_threshold=0.4)
    a = evaluate(off, _point(base, sensitive_threshold=0.5), **_kw(tiny_llama, tokenizer))
    b = evaluate(on, p, **_kw(tiny_llama, tokenizer))
    assert "error" not in b and b["metrics"]["predicted_weight_memory_gb"] < a["metrics"]["predicted_weight_memory_gb"]
    bits = {lp["bit_width"] for lp in json.loads(next(Path(b["dir"]).rglob("quant_plan.json")).read_text())["layers"]}
    assert 3 in bits
    with pytest.raises(ValueError):
        technique_space(on.cfg).make({"low_threshold": 0.5})  # above search.low_threshold_max
    for bad in ({"search.joint_plan": True}, {"search.stage1_methods": ["bitsandbytes_with_rtn_act"]}):
        with pytest.raises(ValueError, match="low_threshold_max"):  # the joint plan never gives 3 bits; bnb cannot
            technique_space(on.cfg.with_overrides(bad))


def test_an_earlier_runs_tries_without_3_bit_layers_still_count_in_the_final_pick(cfg):
    # Mohammad, 2026-10-27, "Restart now with 3-bit layers": the 8/4 run's 0.909 GB model is the same model as
    # low threshold 0, so it stays a candidate for the smallest model
    base = cfg.with_overrides({"search.joint_plan": False})
    old = start_run(base.with_overrides({"run.run_id": "a"}))
    log = search.TriedLog(search.tried_path(old), "a")
    metrics = {"ppl_val": 9.0, "predicted_weight_memory_gb": 0.5}
    log.add(old, "mobo", {"n": 1, "point": _point(base), "windows": 6, "over_limit": False, "ok": True, "met": True,
                          "metrics": metrics}, {"metrics": metrics, "dir": "d"})
    new = start_run(base.with_overrides({"run.run_id": "b", "search.low_threshold_max": 0.8}))
    [t] = search.TriedLog(search.tried_path(new), "b").known(new, 6, ["predicted_weight_memory_gb", "ppl_val"])
    assert t["point"] == {**_point(base), "low_threshold": 0.0} and t["earlier_run"] == "a"


def test_a_tight_memory_limit_is_not_met_and_says_by_how_much(cfg, tiny_llama, tokenizer, monkeypatch):
    rows = []
    monkeypatch.setattr(runner, "stage1_row", lambda name: rows.append(name) or stage1_row(name))
    ctx = start_run(cfg.with_overrides({"requirement.target_memory_gb": 1e-9}))
    r = evaluate(ctx, _point(cfg), **_kw(tiny_llama, tokenizer))
    assert rows[-1] == "rtn_with_rtn_act_joint"  # the built model follows the joint weight x activation plan
    assert not r["met"] and r["shortfall"]["target_memory_gb"] > 0
    # the size follows from the plan, so the model is not built: no Stage 3 report, no perplexity
    assert r["not_built"] and "ppl_val" not in r["metrics"] and not (Path(r["dir"]) / "stage_3").exists()
    t = Recorder(ctx, "x", 6, **_kw(tiny_llama, tokenizer))(_point(cfg))
    assert not t["ok"] and 0 < t["violation"] < FAILED and "not built" in t["error"]
    assert t["cost"] == 0  # only built models use up the budget


def test_tries_over_the_limit_do_not_use_up_the_budget_but_are_capped(cfg, tiny_llama, tokenizer):
    c = cfg.with_overrides({"requirement.target_memory_gb": 1e-9, "search.max_tries_per_budget": 3})
    rec = Recorder(start_run(c), "mfbo", 6, **_kw(tiny_llama, tokenizer))
    run_mfbo(rec, technique_space(c), budget=1, seed=0, eta=2, rungs=2)
    assert len(rec.trials) == 3 and rec.spent == 0  # nothing built, so it stops at budget x 3 tries


def test_vllm_latency_is_measured_on_the_stage2_model(cfg, tiny_llama, tokenizer, monkeypatch):
    seen = []

    def measure(model, tok, plan, val, held, ev, base, group, acts=None, act_group_size=128):
        if plan is not None:
            require_bits_only(plan, "the export")  # as the real exports do
        ws = [m.weight for m in model.model.layers.modules() if isinstance(m, torch.nn.Linear)]
        seen.append((plan, acts, sum((w == 0).sum().item() for w in ws) / sum(w.numel() for w in ws)))
        return {"vllm_decode_ms_per_token": 3.0, "vllm_ppl_val": 9.0, "vllm_size_gb": 0.1}

    monkeypatch.setattr(vllm_backend, "measure", measure)
    c = cfg.with_overrides({"eval.vllm_python": "py", "search.objectives": ["ppl_val", "vllm_decode_ms_per_token"]})
    ctx = start_run(c)
    rec = Recorder(ctx, "x", 6, **_kw(tiny_llama, tokenizer))
    t = rec(_point(c))
    chained = [x for x in seen if x[0] is not None]  # the other call is the uncompressed row's (cached)
    assert t["ok"] and t["values"][1] == 3.0 and len(chained) == 1, t["error"]
    plan, acts, zero_share = chained[0]
    row = next(x for x in json.loads((ctx.run_dir / "search" / "points" / Path(t["dir"]).name / "stage_3" /
                                      "results.json").read_text())["rows"] if x["variant"] == "framework")
    # the model is pruned (at least the planned share is zero), the export gets the bits only, activations rounded
    assert zero_share >= row["metrics"]["decoder_weights_removed"] > 0.1
    assert max(lp.pruning_ratio for lp in plan.layers) == 0 and acts is not None
    assert "Stage 2 model" in row["info"]["backends"] and "vllm_error" not in row["info"]

    # a plan vLLM cannot load: the try fails and says why
    def refuse(*a, **k):
        raise vllm_backend.VLLMError("3-bit GPTQ is not supported")

    monkeypatch.setattr(vllm_backend, "measure", refuse)
    t = rec(_point(c, prune_ratio_aggressive=0.5))
    assert not t["ok"] and t["values"] == [FAILED, FAILED] and "3-bit GPTQ" in t["error"]
    assert not rec(_point(c, prune_ratio_aggressive=0.5))["cached"]  # a failure is tried again, not cached


def test_a_backend_objective_stops_before_any_try(cfg):
    # llama.cpp and TensorRT-LLM test only the final model (Stage 4), so no try has their metrics to optimise; vLLM
    # may run in tries since 2026-10-29 (test_search_vllm_latency.py), but only with eval.vllm_python
    c = cfg.with_overrides({"eval.llamacpp_dir": "ll", "search.objectives": ["ppl_val", "llamacpp_decode_ms_per_token"]})
    with pytest.raises(ValueError, match="Stage 4"):
        run_search(start_run(c))
    c = cfg.with_overrides({"search.objectives": ["ppl_val", "vllm_decode_ms_per_token"]})
    with pytest.raises(ValueError, match="vllm_python"):
        run_search(start_run(c))


def test_a_try_and_the_final_model_never_share_a_cache_entry(cfg):
    # the final model runs the backends; a try's backend-free numbers must not be read back for it
    ctx = start_run(cfg.with_overrides({"eval.vllm_python": "py"}))
    point = technique_space(cfg).make({})
    tries = ctx.cfg.with_overrides(search.NO_BACKENDS)
    assert search.point_key(ctx, tries, point, []) != search.point_key(ctx, ctx.cfg, point, [])


def test_mfbo_measures_the_best_on_more_windows(cfg, tiny_llama, tokenizer):
    rec = Recorder(start_run(cfg), "mfbo", 6, **_kw(tiny_llama, tokenizer))
    run_mfbo(rec, technique_space(cfg), budget=2, seed=0, eta=2, rungs=2)
    rungs = [t["windows"] for t in rec.trials]
    assert rungs[:2] == [3, 3] and rungs[2] == 6  # 2 rough tries, the better one on all the windows
    rough = rec.trials[:2]
    assert rec.trials[2]["point"] == min(rough, key=lambda t: _rank_key(t, rough))["point"]  # the better rough one
    assert rec.spent >= 2


def test_run_search_compares_the_searchers_and_writes_the_report(cfg, tiny_llama, tokenizer):
    c = cfg.with_overrides({"search.budget": 2, "search.mfbo_eta": 3})
    ctx = start_run(c)
    out = run_search(ctx, **_kw(tiny_llama, tokenizer))
    trials = json.loads(out["search_trials"].read_text())
    assert {t["searcher"] for t in trials} == {"mobo", "mfbo", "nsga3"}
    for name in ("mobo", "nsga3", "mfbo"):
        assert sum(t["cost"] for t in trials if t["searcher"] == name) >= 2
    wb = openpyxl.load_workbook(out["search_xlsx"])
    assert wb.sheetnames == ["Trials", "Pareto", "Searcher comparison", "Best configs"]
    assert wb["Trials"].max_row == len(trials) + 1
    text = out["search_report"].read_text()
    assert "Best trade-off settings" in text and "Search methods compared" in text and "at most 1.0" in text
    assert out["search_hypervolume"].exists()


class _AllOverTheLimit(Recorder):
    """A Recorder whose every point is over the limit (not built, cost 0), without building anything."""

    def __init__(self, cfg):
        self.searcher, self.full, self.trials = "nsga3", 6, []
        self.objectives, self.tries_per_budget = cfg.search.objectives, 3

    def __call__(self, point, windows=None):
        t = {"cost": 0.0, "ok": False, "met": False, "values": [FAILED] * len(self.objectives), "violation": 1.0,
             "point": point}
        self.trials.append(t)
        return t


def test_nsga3_keeps_asking_while_tries_are_not_built_and_stops_at_the_cap(cfg):
    rec = _AllOverTheLimit(cfg)
    run_nsga3(rec, technique_space(cfg), budget=2, seed=0, pop_size=4)
    assert len(rec.trials) == 6 and rec.spent == 0  # budget x 3 tries, none built


def _fake_evaluate(over=lambda p: p["sensitive_threshold"] > 0.3, crash=lambda p: False):
    """evaluate() without building: a point is over the limit by `over`, crashes by `crash` (before building, or
    while building when it returns "building"), else measured from its settings (lower threshold, lower perplexity)."""
    seen = set()

    def fake(ctx, point, max_windows=None, **kw):
        key = json.dumps([point, max_windows], sort_keys=True)
        base = {"dir": "d", "cached": key in seen}
        if c := crash(point):  # a failure is not cached
            return {**base, "error": "RuntimeError: boom", **({"attempted": True} if c == "building" else {})}
        size = 0.5 + point["sensitive_threshold"]
        seen.add(key)
        if over(point):
            return {**base, "metrics": {"predicted_weight_memory_gb": size}, "errors": {},
                    "not_built": "over the limit, so not built", "met": False,
                    "shortfall": {"target_memory_gb": size - 0.8}}
        return {**base, "metrics": {"ppl_val": 10 + point["sensitive_threshold"] + (max_windows or 0) / 100,
                                    "decode_ms_per_token_mean": 1 + point["prune_ratio_aggressive"],
                                    "predicted_weight_memory_gb": size}, "errors": {}, "met": True, "shortfall": {}}
    return fake


def test_more_tries_never_rebuild_a_combination_an_earlier_run_tried(cfg, monkeypatch):
    # Mohammad, 2026-10-26: "if we run 30 tries and we do not find a suitable model, we add 10 more tries of
    # DIFFERENT combinations"; the combinations tried are kept in a CSV with the cache
    built = []
    fake = _fake_evaluate(over=lambda p: False)
    monkeypatch.setattr(search, "evaluate", lambda ctx, point, max_windows=None, **kw:
                        built.append((ctx.run_id, json.dumps([point, max_windows], sort_keys=True)))
                        or fake(ctx, point, max_windows))
    c = cfg.with_overrides({"search.searchers": ["mobo"], "search.extra_stage1": []})
    first = start_run(c.with_overrides({"search.budget": 2, "run.run_id": "b2"}))
    run_search(first)
    csv_path = search.tried_path(first)
    assert csv_path.exists() and len(csv_path.read_text().splitlines()) == 1 + 2
    second = start_run(c.with_overrides({"search.budget": 4, "run.run_id": "b4"}))
    out = run_search(second)
    old = {k for r, k in built if r == "b2"}
    new = [k for r, k in built if r == "b4"]
    assert len(new) == 2 and not old & set(new)  # 2 more, both new: the first 2 came back from the CSV
    trials = json.loads(out["search_trials"].read_text())
    assert [t["earlier_run"] for t in trials] == ["b2", "b2", None, None]
    assert len(csv_path.read_text().splitlines()) == 1 + 4
    assert "an earlier run already built, so not built again" in out["search_report"].read_text()


def test_the_final_pick_sees_an_earlier_runs_good_tries_this_run_did_not_propose_again(cfg, monkeypatch):
    # the limit changed (Mohammad, 2026-10-26: "then increase the threshold to 11.5"), so the searcher proposes other
    # points; the earlier run's models under the new limit must still count for the final model
    monkeypatch.setattr(search, "evaluate", _fake_evaluate(over=lambda p: False))
    picked = []
    monkeypatch.setattr(search, "final_model", lambda ctx, trials, tasks, **kw: picked.extend(trials))
    c = cfg.with_overrides({"search.searchers": ["mobo"], "search.extra_stage1": [], "search.budget": 1})
    first = start_run(c.with_overrides({"run.run_id": "a"}))
    windows = json.loads(run_search(first)["search_trials"].read_text())[0]["windows"]
    log = search.TriedLog(search.tried_path(first), "a")
    good, over = _point(c, sensitive_threshold=1 / 3), _point(c, sensitive_threshold=0.7)
    trial = {"windows": windows, "over_limit": False, "ok": True, "met": True}
    wide = start_run(c.with_overrides({"run.run_id": "a", "search.stage1_methods": ["rtn_with_rtn_act",
                                                                                     "gptq_with_rtn_act"]}))
    gptq = {**good, "stage1_method": "gptq_with_rtn_act"}  # since taken out of search.stage1_methods
    for n, point, size in ((5, good, 0.5), (6, over, 1.5), (7, gptq, 0.2)):  # 1.5 GB: over the 1 GB limit now
        metrics = {"ppl_val": 9.0, "decode_ms_per_token_mean": 1.0, "predicted_weight_memory_gb": size}
        log.add(wide, "mobo", {**trial, "n": n, "point": point, "metrics": metrics}, {"metrics": metrics, "dir": "d"})
    log.add(first, "extra", {**trial, "n": 8, "point": {**good, "sensitive_threshold": 0.15}, "metrics": metrics},
            {"metrics": metrics, "dir": "d"})  # an extra try may be the final model too
    picked.clear()
    run_search(start_run(c.with_overrides({"run.run_id": "b"})))
    earlier = {t["n"]: t for t in picked if t.get("from_log") and t["n"] in (5, 6, 7, 8)}
    assert earlier[5]["point"] == good and earlier[5]["met"] and earlier[5]["values"] == [9.0, 1.0]  # full precision
    assert not earlier[6]["met"]  # the requirement checked again, not copied
    assert 7 not in earlier and earlier[8]["searcher"] == "extra"  # 7 is outside this run's search space
    assert len(picked) == len({json.dumps([t["point"], t["windows"]], sort_keys=True) for t in picked})  # no doubles
    picked.clear()
    run_search(start_run(c.with_overrides({"run.run_id": "b2", "calibration.seq_len": 64})))
    assert not [t for t in picked if t.get("earlier_run") == "a" and t["n"] in (5, 6)]  # other settings: not the same


def test_a_setting_the_techniques_do_not_read_never_makes_a_new_model(cfg, monkeypatch):
    # Colab, 2026-10-26: MOBO #22 and #23 differed only in QuaRot's key bits under RTN KV and built the same model
    # twice; Mohammad: "must not retry combinations we already tried"
    built = []
    fake = _fake_evaluate(over=lambda p: False)

    def evaluate(ctx, point, max_windows=None, **kw):
        r = fake(ctx, point, max_windows)
        built.extend([] if r["cached"] else [point])
        return r

    monkeypatch.setattr(search, "evaluate", evaluate)
    c = cfg.with_overrides({"search.stage3_methods": ["rtn_kv", "quarot_kv"],
                            "search.stage1_methods": ["rtn_with_rtn_act", "rtn_with_smoothquant"]})
    ctx = start_run(c.with_overrides({"run.run_id": "a"}))
    log = search.TriedLog(search.tried_path(ctx), "a")
    rec = Recorder(ctx, "mobo", 6, tried=log)
    base = _point(c, stage3_method="rtn_kv", quarot_k_bits=4, smoothquant_alpha=0.5)
    first = rec(base)
    same = rec({**base, "quarot_k_bits": 2, "smoothquant_alpha": 0.9})  # RTN KV and RTN activations read neither
    assert len(built) == 1 and same["values"] == first["values"] and same["earlier_run"] == "a"
    assert first["cost"] == 1 and same["cost"] == 0  # nothing new: no budget used
    assert rec(base)["earlier_run"] is None and len(built) == 1  # the very same point: the cache, as before
    rec({**base, "stage3_method": "quarot_kv"})
    rec({**base, "stage3_method": "quarot_kv", "quarot_k_bits": 2})  # only QuaRot KV's standard row reads them
    rec({**base, "smoothquant_alpha": 0.9, "stage1_method": "rtn_with_smoothquant"})
    rec({**base, "smoothquant_alpha": 0.2, "stage1_method": "rtn_with_smoothquant"})  # SmoothQuant reads its strength
    assert len(built) == 4
    later = Recorder(start_run(c.with_overrides({"run.run_id": "b"})), "mobo", 6,
                     tried=search.TriedLog(search.tried_path(ctx), "b"))
    replay = later({**base, "quarot_k_bits": 8})
    assert replay["earlier_run"] == "a" and len(built) == 4 and replay["cost"] == 1  # nor in a later run, replayed
    again = later({**base, "quarot_k_bits": 3, "smoothquant_alpha": 0.1})  # the same model again in that run
    assert again["earlier_run"] == "a" and again["cost"] == 0 and len(built) == 4


def test_two_thresholds_that_give_the_same_plan_build_one_model(cfg, tiny_llama, tokenizer, monkeypatch):
    # Colab, 2026-11-01, structonly run: #11, #14 and #17 (thresholds 0.8465 and 0.8418 between the same two layer
    # ranks) gave the same 8/4-bit plan and the same numbers, yet each was built and used up a try; Mohammad: no
    # repeated combinations
    c = cfg.with_overrides({"search.joint_plan": False, "stage0.guard_top_k": 0})
    ctx = start_run(c)
    builds = []
    real = runner.run_stage
    monkeypatch.setattr(runner, "run_stage", lambda *a, **k: builds.append(1) or real(*a, **k))
    rec = Recorder(ctx, "mobo", c.eval.max_windows, tried=search.TriedLog(search.tried_path(ctx), ctx.run_id),
                   **_kw(tiny_llama, tokenizer))
    first = rec(_point(c, sensitive_threshold=0.46))
    same = rec(_point(c, sensitive_threshold=0.47))  # 4 layers: ranks 0, 1/3, 2/3, 1, so no rank in between
    assert first["ok"] and same["ok"] and len(builds) == 1
    assert same["values"] == first["values"] and same["plan_model"] == first["plan_model"]
    assert first["cost"] == 1 and same["cost"] == 0  # nothing new: no budget used
    other = rec(_point(c, sensitive_threshold=0.2))  # protects one more layer: another plan, another model
    assert len(builds) == 2 and other["plan_model"] != first["plan_model"] and other["cost"] == 1
    pruned = rec(_point(c, sensitive_threshold=0.46, prune_ratio_aggressive=0.2))  # another pruning share
    assert len(builds) == 3 and pruned["cost"] == 1
    kv = rec(_point(c, sensitive_threshold=0.47, stage3_method="h2o"))  # another technique on the same plan
    assert len(builds) == 4 and kv["cost"] == 1
    lctx = start_run(c.with_overrides({"run.run_id": "later"}))  # a relaunch with more tries
    later = Recorder(lctx, "mobo", c.eval.max_windows, tried=search.TriedLog(search.tried_path(lctx), "later"),
                     **_kw(tiny_llama, tokenizer))
    replay = later(_point(c, sensitive_threshold=0.46))  # replayed from search_tried.csv: a try, nothing built
    again = later(_point(c, sensitive_threshold=0.465))  # a new threshold on the replayed try's plan
    assert replay["earlier_run"] == ctx.run_id and replay["cost"] == 1
    assert len(builds) == 4 and again["values"] == first["values"] and again["cost"] == 0


def test_a_3_bit_threshold_below_every_layer_keys_the_same_model_as_none(cfg):
    # point_key() drops low_bits with a 0 threshold only; the plan, the same in both, decides the model
    on = start_run(cfg.with_overrides({"search.joint_plan": False, "search.low_threshold_max": 0.4}))
    plans = type("P", (), {"plans": {}})()
    from sdf.stage0.planner import CompressionPlan, LayerPlan

    def plan(bits):
        return CompressionPlan(tuple(LayerPlan(i, b, 0.0, b == 8, 0.5) for i, b in enumerate(bits)), "sensitivity",
                               0.5, 0.0)

    keys = [search.model_key(start_run(on.cfg.with_overrides({"stage0.low_threshold": t})),
                             _point(on.cfg, low_threshold=t), plan([4, 8]), plans) for t in (0.0, 0.05)]
    assert keys[0] == keys[1]
    assert search.model_key(on, _point(on.cfg, low_threshold=0.05), plan([3, 8]), plans) != keys[0]


def test_an_extra_stage1_try_can_be_the_final_model(cfg, monkeypatch):
    # the 11.5 run: the QuIP# extra try (0.88 GB at 11.02) was smaller and better than every searcher's try, and the
    # goal is the smallest model under the limit (Mohammad, 2026-10-26)
    fake = _fake_evaluate(over=lambda p: False)
    monkeypatch.setattr(search, "evaluate", lambda ctx, point, max_windows=None, **kw: (
        lambda r: {**r, "metrics": {**r["metrics"], "ppl_val": 9.0}} if point["stage1_method"].startswith("gptq")
        else r)(fake(ctx, point, max_windows)))
    monkeypatch.setitem(search.SEARCHERS, "mobo", lambda rec, space, budget, seed, **kw: rec(
        space.make({"stage1_method": "rtn_with_rtn_act"})))
    picked = []
    monkeypatch.setattr(search, "final_model", lambda ctx, trials, tasks, **kw: picked.extend(trials))
    c = cfg.with_overrides({"search.searchers": ["mobo"], "search.budget": 1,
                            "search.stage1_methods": ["rtn_with_rtn_act", "gptq_with_rtn_act"],
                            "search.extra_stage1": ["gptq_with_rtn_act"]})
    run_search(start_run(c.with_overrides({"run.run_id": "a"})))
    best = min((t for t in picked if t["full"] and t["met"]), key=lambda t: t["values"])
    assert best["searcher"] == "extra" and best["point"]["stage1_method"] == "gptq_with_rtn_act"
    picked.clear()  # run again: the extra try comes back from the CSV and is also an earlier run's logged row
    bases, extra_tries = [], search.extra_tries
    monkeypatch.setattr(search, "extra_tries", lambda *a, best_from=None, **kw: bases.extend(best_from)
                        or extra_tries(*a, best_from=best_from, **kw))
    run_search(start_run(c.with_overrides({"run.run_id": "b"})))
    assert bases and all(t["searcher"] != "extra" for t in bases)  # an extra try is never the extras' base
    best = min((t for t in picked if t["full"] and t["met"]), key=lambda t: t["values"])
    assert best["searcher"] == "extra" and not best.get("from_log")  # this run's try, so this run's label


def test_the_tried_log_reuses_only_good_results_under_the_same_settings(cfg):
    ctx = start_run(cfg.with_overrides({"run.run_id": "a"}))
    log = search.TriedLog(search.tried_path(ctx), "a")
    space = technique_space(cfg)
    good, bad = space.make({"sensitive_threshold": 0.3}), space.make({"sensitive_threshold": 0.6})
    trial = {"n": 1, "windows": 6, "over_limit": False, "ok": True, "met": True, "metrics": {"ppl_val": 10.5}}
    log.add(ctx, "mobo", {**trial, "point": good}, {"metrics": {"ppl_val": 10.5}, "dir": "d"})
    log.add(ctx, "mobo", {**trial, "point": bad, "ok": False}, {"error": "OutOfMemoryError", "dir": "d"})
    with search.tried_path(ctx).open("a", encoding="utf-8") as f:
        f.write('x,b,mobo,3,6,"{\\"metr')  # a row cut short by a crash
    later = search.TriedLog(search.tried_path(ctx), "b")
    assert later.get(ctx, good, 6)["metrics"] == {"ppl_val": 10.5} and later.get(ctx, good, 6)["run_id"] == "a"
    assert later.get(ctx, bad, 6) is None  # a failure may pass next time: built again
    assert later.get(ctx, good, 3) is None  # more or fewer windows: a new measurement
    changed = start_run(cfg.with_overrides({"run.run_id": "b", "calibration.seq_len": 64}))
    assert later.get(changed, good, 6) is None  # other settings: a new combination
    other = space.make({"sensitive_threshold": 0.4})
    log.add(ctx, "mobo", {**trial, "point": other, "n": 3}, {"metrics": {"ppl_val": 10.7}, "dir": "d"})
    again = search.TriedLog(search.tried_path(ctx), "c")  # the row after the cut one starts on its own line
    assert len(again.rows) == 2 and again.get(ctx, other, 6)["metrics"] == {"ppl_val": 10.7}


def test_only_models_built_for_this_searcher_use_up_the_budget(cfg, monkeypatch):
    crash = {128: "before", 64: "building"}
    monkeypatch.setattr(search, "evaluate", _fake_evaluate(crash=lambda p: crash.get(p["calib_samples"])))
    rec = Recorder(start_run(cfg), "x", 6)
    built = _point(cfg, sensitive_threshold=0.2)
    assert rec(built)["cost"] == 1 and rec(built, 3)["cost"] == 0.5
    assert rec(built)["cost"] == 0 and rec(built)["built"]  # this searcher already has it on all windows
    assert rec(_point(cfg, sensitive_threshold=0.8))["cost"] == 0  # over the limit
    t = rec(_point(cfg, sensitive_threshold=0.2, calib_samples=128))
    assert t["cost"] == 0 and not t["built"] and not t["over_limit"]  # a crash before building builds nothing
    t = rec(_point(cfg, sensitive_threshold=0.2, calib_samples=64))
    assert t["cost"] == 1 and t["built"] and not t["ok"]  # a model was built, then measuring it failed
    assert rec(_point(cfg, sensitive_threshold=0.2, calib_samples=64))["cost"] == 1  # not cached, so rebuilt
    assert rec.spent == 3.5


def test_mfbo_never_gives_more_windows_to_a_point_that_was_not_built(cfg, monkeypatch):
    monkeypatch.setattr(search, "evaluate", _fake_evaluate())
    rec = Recorder(start_run(cfg), "mfbo", 9)
    run_mfbo(rec, technique_space(cfg), budget=3, seed=0, eta=3, rungs=3)
    for t in rec.trials:
        if t["windows"] > 2:  # promoted: measured and fine on the rung below
            below = [o for o in rec.trials[: t["n"] - 1] if o["point"] == t["point"] and o["windows"] < t["windows"]]
            assert below and all(o["ok"] for o in below)
    assert any(t["windows"] == 9 for t in rec.trials) and rec.spent >= 3


def test_mobo_learns_from_points_over_the_limit(cfg, monkeypatch):
    from optuna.trial import TrialState

    monkeypatch.setattr(search, "evaluate", _fake_evaluate())
    rec = Recorder(start_run(cfg.with_overrides({"search.max_tries_per_budget": 4})), "mobo", 6)
    study = run_mobo(rec, technique_space(cfg), budget=12, seed=0)
    over = [t for t in rec.trials if t["over_limit"]]
    done = study.get_trials(states=(TrialState.COMPLETE,))
    assert over and len(done) == len(rec.trials)  # every point over the limit taught the model, none failed
    assert all((fz.constraints["requirement"] > 0) == t["over_limit"] for fz, t in zip(done, rec.trials))
    # after the 10 random start-up tries the model keeps to the part under the limit (75% of the space is over it)
    late = rec.trials[10:]
    assert sum(t["over_limit"] for t in late) / len(late) < 0.25  # 0.62 when they were told as failed


def test_check_uses_the_search_memory_metric_and_held_out_ppl_is_never_an_objective(cfg, monkeypatch):
    m = {"model_size_gb": 2.2, "predicted_weight_memory_gb": 0.9}  # a simulated method's 16-bit size vs the plan
    assert search.check_requirement(cfg, m).met and not cfg.requirement.check(m).met
    monkeypatch.setattr(search, "_build_and_measure", lambda *a: {"metrics": {**m, "ppl_val": 10.0}, "errors": {}})
    assert evaluate(start_run(cfg), _point(cfg))["met"]  # after the build too
    with pytest.raises(ValueError, match="memory_metric"):
        run_search(start_run(cfg.with_overrides({"search.memory_metric": "model_size_gb"})))
    with pytest.raises(ValueError, match="ppl_heldout"):
        run_search(start_run(cfg.with_overrides({"search.objectives": ["ppl_heldout", "ppl_val"]})))


def test_mobo_does_not_keep_proposing_a_point_that_fails_after_building(cfg, monkeypatch):
    from optuna.trial import TrialState

    # every H2O model is built and then fails (not cached), the rest are measured
    monkeypatch.setattr(search, "evaluate", _fake_evaluate(over=lambda p: False,
                                                           crash=lambda p: p["stage3_method"] == "h2o" and "building"))
    rec = Recorder(start_run(cfg), "mobo", 6)
    study = run_mobo(rec, technique_space(cfg), budget=20, seed=0)
    assert not study.get_trials(states=(TrialState.FAIL,))  # the failures taught the model
    late = rec.trials[10:]
    assert sum(t["point"]["stage3_method"] == "h2o" for t in late) / len(late) < 0.25


def test_no_prune_choice_builds_the_unpruned_model(cfg, tiny_llama, tokenizer):
    """Mohammad, 2026-12-15: "no kv cache no pruning can be one of the settings": no_prune is unstructured pruning at a
    share of 0, so nothing is removed and it is the same point (and cache entry) as that."""
    from sdf.search_space import NO_PRUNE

    cfg = cfg.with_overrides({"search.stage2_methods": ["unstructured_prune", NO_PRUNE],
                              "search.stage3_methods": ["rtn_kv", "none"]})
    ctx = start_run(cfg)
    kw = _kw(tiny_llama, tokenizer)
    r = evaluate(ctx, _point(cfg, stage2_method=NO_PRUNE, stage3_method="none", prune_ratio_aggressive=0.2), **kw)
    assert "error" not in r, r
    assert r["metrics"].get("decoder_weights_removed", 0) == 0
    same = evaluate(ctx, _point(cfg, stage2_method="unstructured_prune", stage3_method="none",
                                prune_ratio_aggressive=0.0), **kw)
    assert same["cached"] and same["dir"] == r["dir"]
    pruned = evaluate(ctx, _point(cfg, stage2_method="unstructured_prune", stage3_method="none",
                                  prune_ratio_aggressive=0.2), **kw)
    assert pruned["dir"] != r["dir"]


def test_no_prune_needs_unstructured_pruning_down_to_share_0(cfg):
    """Review 2026-12-16: no_prune is built as unstructured pruning at share 0, so a space without that point would
    crash the whole search on its first no-pruning try; the space refuses such a config up front."""
    from sdf.search_space import NO_PRUNE

    with pytest.raises(ValueError, match="no_prune"):
        technique_space(cfg.with_overrides({"search.stage2_methods": ["structured_prune", NO_PRUNE]}))
    with pytest.raises(ValueError, match="no_prune"):
        technique_space(cfg.with_overrides({"search.stage2_methods": ["unstructured_prune", NO_PRUNE],
                                            "search.ranges": {"prune_ratio_aggressive": [0.1, 0.3]}}))
    technique_space(cfg.with_overrides({"search.stage2_methods": ["unstructured_prune", NO_PRUNE],
                                        "search.ranges": {"prune_ratio_aggressive": [0.0, 0.3]}}))


def test_no_prune_point_is_keyed_as_unpruned_before_search_tried_csv(cfg, tiny_llama, tokenizer):
    """Colab 2026-12-15: MOBO's first no_prune proposal crashed in the search_tried.csv key (KeyError 'no_prune')
    before evaluate() mapped it. The Recorder now keys it as unstructured pruning at share 0, and an earlier run's
    row for that point is reused."""
    from sdf.search_space import NO_PRUNE

    cfg = cfg.with_overrides({"search.stage2_methods": ["unstructured_prune", NO_PRUNE],
                              "search.stage3_methods": ["rtn_kv", "none"]})
    old, new = start_run(cfg), start_run(cfg)
    kw = _kw(tiny_llama, tokenizer)
    no_prune = _point(cfg, stage2_method=NO_PRUNE, stage3_method="none")
    first = Recorder(old, "mobo", 6, tried=search.TriedLog(search.tried_path(old), "old"), **kw)(no_prune)
    assert first["ok"] and first["point"]["stage2_method"] == "unstructured_prune"
    assert first["point"]["prune_ratio_aggressive"] == 0.0
    log = search.TriedLog(search.tried_path(new), "new")
    assert log.get(new, no_prune | {"stage2_method": "unstructured_prune", "prune_ratio_aggressive": 0.0}, 6)
    again = Recorder(new, "mobo", 6, tried=log, **kw)(no_prune)  # a later run: reused, not built again
    assert again["ok"] and again["earlier_run"] == "old"


def test_a_run_without_limits_reports_no_prune_and_picks_a_final_model(cfg, tiny_llama, tokenizer, monkeypatch):
    """Colab 2026-12-16: the accuracy + size search (Mohammad 2026-12-15: "no need to run with limits") ended in
    KeyError 'no_prune' while writing the report, and built no final model because no try "met" limits that were not
    set. Without limits every try is within them, the report labels "No pruning", and the final pick runs."""
    from sdf.search_space import NO_PRUNE

    c = cfg.with_overrides({"requirement.target_memory_gb": None, "search.searchers": ["mobo"], "search.budget": 2,
                            "search.stage2_methods": ["unstructured_prune", NO_PRUNE],
                            "search.stage3_methods": ["rtn_kv", "none"]})
    assert c.requirement.check({}).targets_set is False
    monkeypatch.setitem(search.SEARCHERS, "mobo", lambda rec, space, budget, seed, **kw: [rec(space.make(
        {"stage2_method": s2, "stage3_method": "none", "calib_samples": 16})) for s2 in (NO_PRUNE, "unstructured_prune")])
    picked = []
    monkeypatch.setattr(search, "final_model", lambda ctx, trials, tasks, **kw: picked.extend(trials))
    out = run_search(start_run(c), **_kw(tiny_llama, tokenizer))
    trials = json.loads(out["search_trials"].read_text())
    assert len(trials) == 2 and all(t["ok"] and t["met"] for t in trials)
    assert min((t for t in picked if t["full"] and t["met"]), key=lambda t: t["values"])
    assert "No pruning" in out["search_report"].read_text()


def test_within_limits_counts_a_run_without_limits():
    from sdf.requirements import RequirementCheck

    assert search.within_limits(RequirementCheck(met=None, targets_set=False))
    assert search.within_limits(RequirementCheck(met=True))
    assert not search.within_limits(RequirementCheck(met=False))
    assert not search.within_limits(RequirementCheck(met=None))  # limits set but a number not measured
