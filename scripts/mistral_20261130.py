"""The full framework (Stages 0 to 4) on Mistral-7B-v0.3, searched with MOBO (Mohammad, 2026-11-30: "try mistral7b
full framework, lowest ppl and latency. expected size should be half if possible"; then "0.3", and "yes" to: maximise
accuracy and minimise vLLM decode latency; limits: accuracy at most 20% below FP16 Mistral, vLLM decode faster than
FP16, size at most half of FP16; 30 tries, then 10 more each round; perplexity measured, not a goal).

    python scripts/mistral_20261130.py baseline           # FP16 Mistral: vLLM decode, accuracy, size -> baseline.json
    python scripts/mistral_20261130.py search 30 [RUN_ID]  # the search, limits from baseline.json; then 40, 50, ...
    python scripts/mistral_20261130.py search-size 40 [RUN_ID]  # accuracy + size search (2026-12-15); then 50, 60, ...

Settings come from main.py's build_config() (a Colab wrapper sets VLLM_PYTHON etc. on main), with the overrides
below. Both steps share CACHE_DIR, so the search reuses the FP16 baseline and each round reuses the tries before it
(search_tried.csv): raising the budget by 10 with the same seed adds 10 new tries.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

MODEL = "mistralai/Mistral-7B-v0.3"
# 500 questions per task in each try and in the FP16 baseline the limits come from; the final model gets the full sets
# (Mohammad, 2026-11-30, "A": a try's accuracy after Stage 3 on the full sets took ~2 h of a ~3 h try)
TRY_QUESTIONS = 500
BASELINE_RUN = "20261130-colab-a100-mistral7b-v0.3-fp16-q500"
SEARCH_RUN = "20261130-colab-a100-mistral7b-v0.3-acc-lat-q500-b{budget}"
ACC_DROP = 0.20  # accuracy at most 20% below FP16's (relative)
SIZE_SHARE = 0.5  # size at most half of FP16's
OBJECTIVES = ["downstream_acc_mean", "vllm_decode_ms_per_token"]
# weight-only techniques only (Mohammad, 2026-11-30, "ok yes"): the WxAy rows run in vLLM eager mode at 35-42 ms per
# token on TinyLlama against ~2 ms, so they cannot beat FP16 speed; no extra SpQR/QuIP/QuIP# tries (WxAy too)
STAGE1 = ["rtn", "gptq", "awq", "omniquant", "efficientqat"]
# second search (Mohammad, 2026-12-15: "continue the tries and look for the lowest size and highest accuracy"; "no
# need to run with limits, just keep running and give me the best results you found for each category"): goals
# accuracy and predicted size, no limits, Stage 2 may also skip pruning and Stage 3 the KV step ("no kv cache no
# pruning can be one of the settings"); rounds of 10 tries until the units run low
SIZE_RUN = "20261215-colab-a100-mistral7b-v0.3-acc-size-q500-b{budget}"
SIZE_OBJECTIVES = ["downstream_acc_mean", "predicted_weight_memory_gb"]


def _cfg(run_id: str, **over: Any):
    import main

    return main.build_config().with_overrides({
        "model.name": MODEL, "run.run_id": run_id,
        "stage0.profile_dtype": "bfloat16",  # docs/other-models.md: float32 profiling of a 7B model needs ~29 GB
        "requirement.hardware_profile": "A100", "eval.llamacpp_dir": None, "eval.trtllm_python": None, **over})


def limits_from_baseline(fp16: dict[str, float]) -> dict[str, float]:
    """The search limits from the FP16 model's numbers: accuracy at most ACC_DROP below (relative), vLLM decode no
    slower than FP16, predicted weight memory at most SIZE_SHARE of FP16's."""
    for k in ("downstream_acc_mean", "vllm_decode_ms_per_token", "predicted_weight_memory_gb"):
        if not isinstance(fp16.get(k), (int, float)) or not fp16[k] > 0:
            raise ValueError(f"the FP16 baseline has no usable {k}: {fp16.get(k)!r}")
    return {"requirement.min_accuracy": fp16["downstream_acc_mean"] * (1 - ACC_DROP),
            "requirement.target_latency_ms": fp16["vllm_decode_ms_per_token"],
            "requirement.target_memory_gb": fp16["predicted_weight_memory_gb"] * SIZE_SHARE}


def _no_limits() -> dict[str, Any]:
    return {"requirement.target_ppl": None, "requirement.target_vllm_ppl": None, "requirement.target_latency_ms": None,
            "requirement.target_memory_gb": None, "requirement.min_accuracy": None}


def baseline(run_id: str | None = None, inject: dict[str, Any] | None = None) -> Path:
    """The uncompressed model as a search point (no Stage 1, no pruning, no KV step): Hugging Face perplexity and
    accuracy on the search's tasks (full sets), its predicted size, and vLLM's numbers on the saved FP16 files."""
    import main
    from sdf.run import start_run
    from sdf.search import evaluate, technique_space
    from sdf.search_space import NO_QUANT

    cfg = _cfg(run_id or BASELINE_RUN, **_no_limits(), **{
        "search.joint_plan": False, "search.stage1_methods": [NO_QUANT], "search.stage2_methods": ["unstructured_prune"],
        "search.stage3_methods": ["none"], "eval.downstream_tasks": list(main.SEARCH_ACCURACY_TASKS),
        # the same questions per task as each try, so the
        # accuracy limit compares like with like
        "eval.downstream_limit": TRY_QUESTIONS})
    if not cfg.eval.vllm_python:
        raise SystemExit("needs vLLM: set main.VLLM_PYTHON")
    ctx = start_run(cfg)
    space = technique_space(cfg)
    within = {p.name: p for p in space.params}  # main.py's settings, kept inside search.ranges (they change nothing
    # here: no Stage 1, no pruning, no KV step)
    point = space.make({**{k: min(max(v, within[k].low), within[k].high) if within[k].choices is None else v
                           for k, v in cfg.hyperparams.items() if k in within},
                        "stage1_method": NO_QUANT, "stage2_method": "unstructured_prune",
                        "prune_ratio_aggressive": 0.0, "stage3_method": "none"})
    r = evaluate(ctx, point, **(inject or {}))
    out = ctx.run_dir / "baseline.json"
    try:
        limits, problem = limits_from_baseline(r.get("metrics", {})), None
    except ValueError as e:  # the measured numbers are still written, so nothing measured is lost
        limits, problem = None, str(e)
    out.write_text(json.dumps({"model": MODEL, "point": point, "metrics": r.get("metrics", {}),
                               "error": r.get("error"), "errors": r.get("errors"), "limits": limits,
                               "limits_error": problem}, indent=1, default=str), encoding="utf-8")
    return out


def search(budget: str, run_id: str | None = None, baseline_json: str | None = None,
           inject: dict[str, Any] | None = None) -> dict[str, Path]:
    """MOBO with `budget` tries under the limits from the baseline (run baseline() first, same OUTPUT_ROOT)."""
    import main
    from sdf.run import start_run
    from sdf.search import run_search

    path = Path(baseline_json) if baseline_json else Path(main.OUTPUT_ROOT) / BASELINE_RUN / "baseline.json"
    fp16 = json.loads(path.read_text(encoding="utf-8"))
    cfg = _cfg(run_id or SEARCH_RUN.format(budget=budget), **{
        **_no_limits(), **limits_from_baseline(fp16["metrics"]),
        "search.accuracy_try_limit": TRY_QUESTIONS, "eval.downstream_limit": None,  # final model: full sets
        "search.stage1_methods": STAGE1, "search.extra_stage1": [], "search.searchers": ["mobo"], "search.budget": int(budget), "search.objectives": OBJECTIVES,
        "search.latency_metric": "vllm_decode_ms_per_token",
        "stage0.joint_refine_rounds": main.SEARCH_REFINE_ROUNDS})
    return run_search(start_run(cfg), **(inject or {}))


def search_size(budget: str, run_id: str | None = None, inject: dict[str, Any] | None = None) -> dict[str, Path]:
    """MOBO with `budget` tries for the highest accuracy (500 questions per task) and the smallest predicted size, with
    no limits; Stage 2 may also pick no pruning and Stage 3 no KV compression. Earlier tries are reused from search_tried.csv."""
    import main
    from sdf.run import start_run
    from sdf.search import run_search
    from sdf.search_space import NO_PRUNE
    from sdf.stages.methods import NO_KV

    cfg = _cfg(run_id or SIZE_RUN.format(budget=budget), **{
        **_no_limits(), "search.accuracy_try_limit": TRY_QUESTIONS, "eval.downstream_limit": None,  # final: full sets
        "search.stage1_methods": STAGE1, "search.extra_stage1": [],
        "search.stage2_methods": [*main.SEARCH_STAGE2, NO_PRUNE], "search.stage3_methods": [*main.SEARCH_STAGE3, NO_KV],
        "search.searchers": ["mobo"], "search.budget": int(budget), "search.objectives": SIZE_OBJECTIVES,
        "search.latency_metric": "vllm_decode_ms_per_token",
        "stage0.joint_refine_rounds": main.SEARCH_REFINE_ROUNDS})
    return run_search(start_run(cfg), **(inject or {}))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what not in ("baseline", "search", "search-size"):
        raise SystemExit(__doc__)
    print(globals()[what.replace("-", "_")](*sys.argv[2:]))
