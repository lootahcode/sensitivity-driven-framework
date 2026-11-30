"""Accuracy as a search goal (Mohammad, 2026-11-30, Mistral-7B: "make it accuracy as a goal instead of perplexity"):
the searchers minimise every objective, so downstream_acc_mean goes in negated."""

import sys

import pytest

from sdf import search
from sdf.reporting.search import compare_searchers
from sdf.run import start_run


def test_accuracy_is_negated_and_the_rest_kept():
    m = {"downstream_acc_mean": 0.6, "vllm_decode_ms_per_token": 9.0}
    assert search.objective_values(m, ["downstream_acc_mean", "vllm_decode_ms_per_token", "ppl_val"]) == [-0.6, 9.0, None]


def test_reference_point_lies_past_the_worst_value_of_negated_objectives_too():
    ref = search.reference_point([[-0.6, 9.0], [-0.5, 10.0]])
    assert ref[0] == pytest.approx(-0.45) and ref[0] > -0.5  # worse than the worst accuracy (0.5)
    assert ref[1] == pytest.approx(11.0)  # unchanged for a positive objective: 10% past
    assert search.hypervolume([_t(-0.6, 9.0), _t(-0.5, 10.0)], ref) > 0


def _t(acc_value, ms, searcher="mobo", n=1):
    return {"searcher": searcher, "n": n, "point": {"a": acc_value, "b": ms}, "full": True, "met": True, "ok": True,
            "cost": 1.0, "values": [acc_value, ms], "metrics": {"downstream_acc_mean": -acc_value,
                                                               "vllm_decode_ms_per_token": ms}}


@pytest.fixture
def cfg(small_cfg):
    return small_cfg.with_overrides({"search.objectives": ["downstream_acc_mean", "predicted_weight_memory_gb"],
                                     "search.searchers": ["mobo"], "search.budget": 1,
                                     "search.stage1_methods": ["rtn_with_rtn_act"],
                                     "search.stage2_methods": ["unstructured_prune"],
                                     "search.stage3_methods": ["rtn_kv"]})


def test_the_recorder_ranks_higher_accuracy_first(cfg, tmp_path):
    ctx = start_run(cfg)
    accs = iter([0.55, 0.62])

    def evaluator(ctx, point, windows, **kw):
        return {"metrics": {"downstream_acc_mean": next(accs), "predicted_weight_memory_gb": 1.0}, "met": True,
                "cached": False, "dir": str(tmp_path)}

    rec = search.Recorder(ctx, "mobo", 10, evaluator=evaluator)
    low, high = rec({"x": 1}), rec({"x": 2})
    assert low["values"] == [-0.55, 1.0] and high["values"] == [-0.62, 1.0]
    best = min(rec.trials, key=lambda t: t["values"])  # what final_model and extra_tries pick
    assert best is high
    assert search.pareto(rec.trials) == [high]


def test_the_comparison_shows_the_real_accuracy_with_its_direction():
    row = compare_searchers([_t(-0.6, 9.0), _t(-0.5, 8.0, n=2)], ["downstream_acc_mean", "vllm_decode_ms_per_token"])[0]
    key = next(k for k in row if k.startswith("Best "))
    assert "higher is better" in key and row[key] == pytest.approx(0.6)


def test_the_accuracy_goal_needs_the_tasks(cfg):
    with pytest.raises(ValueError, match="downstream_acc_mean"):
        search.run_search(start_run(cfg))


def test_every_try_runs_the_accuracy_tasks_when_accuracy_is_a_goal(cfg, tokenizer, monkeypatch):
    monkeypatch.setitem(sys.modules, "lm_eval", object())  # checked before the tries; no test is run here
    seen = []

    class Stop(Exception):
        pass

    def recorder(ctx, *a, **k):
        seen.append(ctx.cfg.eval.downstream_tasks)
        raise Stop

    monkeypatch.setattr(search, "Recorder", recorder)
    from conftest import fake_texts

    with pytest.raises(Stop):
        search.run_search(start_run(cfg.with_overrides({"search.accuracy_tasks": ["arc_easy"]})), tokenizer=tokenizer,
                          text_loader=fake_texts)
    assert seen == [["arc_easy"]]  # no min_accuracy set: the goal alone makes every try run the tasks


def test_the_per_stage_search_refuses_the_accuracy_goal(cfg):
    from sdf.stage_search import run_stage_search

    with pytest.raises(ValueError, match="downstream_acc_mean"):
        run_stage_search(start_run(cfg.with_overrides({"requirement.target_memory_gb": 1.0})))
