"""Experiments from the advisor feedback of 29 Nov 2026 (Mohammad: "run these first", items 26-28; item 29 is a note
written from saved results). Each writes CSV files and summary.md into <OUTPUT_ROOT>/<run id>/review/ and prints
that folder.

    python scripts/advisor_20261129.py export [RUN_ID]   # 26: quality of the exported vLLM / GGUF files vs HF
    python scripts/advisor_20261129.py kvbench [RUN_ID]  # 27: long contexts and several sequences, 16-bit vs
                                                         #     compressed engine KV cache (needs export's files)
    python scripts/advisor_20261129.py layers [RUN_ID]   # 28: layer-skip rank vs per-layer 4- and 3-bit damage

Settings come from main.py's build_config() (a Colab wrapper sets main.VLLM_PYTHON); llama.cpp's folder and converter
come from LLAMACPP_DIR and LLAMACPP_CONVERT, as in scripts/kv_engines_20261123.py. kvbench reads the models export
kept: run both under one OUTPUT_ROOT with export's default id, or pass EXPORT_DIR (export's review/ folder).
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from review_20261122 import ABLATION_PRUNE, FINALS, TASKS, _cfg, _f, _summary, _write_csv, run1  # noqa: E402

RUN_IDS = {"export": "20261129-advisor-export-quality", "kvbench": "20261129-advisor-kv-long-context",
           "layers": "20261129-advisor-layer-skip-vs-3bit"}
NO_KV = ("Baseline", "E1", "E2", "E4")  # the ablation rows without a KV step: the same model in every engine
# the weight-only compressed models of item 27: each final model with its own pruning share, without its KV step
BENCH_MODELS = {"rtn_snapkv": "E1", "omniquant_infinigen": "E4"}
CONTEXTS, BATCHES, NEW_TOKENS = (512, 2048, 4096), (1, 8, 32), 128
BENCH_KV = [("16-bit KV cache", "auto", "f16"), ("compressed KV cache", "fp8", "q4_0")]  # as kv_engines_20261123
BENCH_CACHE_BYTES = 4 << 30  # vLLM's fixed cache space: holds 32 sequences of 4096 + 128 tokens at 16 bits


def _llamacpp() -> dict[str, str]:
    return {f"eval.llamacpp_{k.lower()}": os.environ[f"LLAMACPP_{k}"] for k in ("DIR", "CONVERT")
            if os.environ.get(f"LLAMACPP_{k}")}


def _engines(cfg) -> None:
    if not (cfg.eval.vllm_python and cfg.eval.llamacpp_dir and cfg.eval.llamacpp_convert):
        raise SystemExit("needs both engines: main.VLLM_PYTHON and the LLAMACPP_DIR / LLAMACPP_CONVERT "
                         "environment variables")


def export_points() -> list[tuple[str, str, dict[str, Any]]]:
    """(final model, ablation row, search point) for every row without a KV step; Baseline once (the uncompressed
    model is the same for both finals)."""
    from sdf.review import ablation_points

    out = []
    for name, f in FINALS.items():
        out += [(name, row, p) for row, p in ablation_points(f, ABLATION_PRUNE)
                if row in NO_KV and not (row == "Baseline" and out)]
    return out


def vllm_scorer(python: str, model_dir: Path, max_len: int):
    """downstream_accuracy's `score`: vllm_worker's "score" mode on the saved checkpoint."""
    from sdf.eval.vllm_backend import VLLMError
    from sdf.eval.worker import run_worker

    def score(requests: list) -> list:
        with tempfile.TemporaryDirectory(prefix="sdf-score-") as tmp:
            return run_worker(python, "vllm_worker.py", {"mode": "score", "model_dir": str(model_dir),
                                                         "max_len": max_len, "requests": requests},
                              Path(tmp), VLLMError)["scores"]
    return score


def export(run_id: str | None = None, inject: dict[str, Any] | None = None) -> Path:
    """Item 26: each model built in Hugging Face, measured there (perplexity, the four tasks), saved in vLLM's and
    llama.cpp's formats and measured again from those files (perplexity; task accuracy in vLLM, scored on the same
    questions and token ids as Hugging Face)."""
    from sdf.eval.downstream import downstream_accuracy
    from sdf.eval.keep import keep_models
    from sdf.run import start_run
    from sdf.search import evaluate, technique_space
    from sdf.search_space import NO_QUANT
    from sdf.stage0.run import setup

    inject = inject or {}
    rows, out_dir, cfg = [], None, None
    for name, row, point in export_points():
        f = FINALS[name]
        cfg = _cfg("run3", run_id or RUN_IDS["export"], **{
            "search.joint_plan": False, "search.stage1_methods": [f["stage1_method"], NO_QUANT],
            "search.stage2_methods": [f["stage2_method"]], "search.stage3_methods": ["none"],
            "requirement.target_memory_gb": None, "requirement.target_ppl": None,
            "requirement.target_vllm_ppl": None, "requirement.target_latency_ms": None,
            "eval.downstream_tasks": TASKS, "eval.downstream_limit": None, "eval.trtllm_python": None, **_llamacpp()})
        _engines(cfg)
        ctx = start_run(cfg)
        out_dir = ctx.run_dir / "review"
        kept = out_dir / "models" / f"{name}_{row}"
        t0 = time.time()
        with keep_models(kept):  # a kept model is built, never read from the cache
            r = evaluate(ctx, technique_space(cfg).make(point), **inject)
        m = r.get("metrics", {})
        res = {"model": name, "row": row, "stage1": point["stage1_method"],
               "prune_share": point["prune_ratio_aggressive"], **({"error": r["error"]} if "error" in r else {}),
               **(r.get("errors") or {}), **m}
        if (kept / "vllm" / "model").is_dir():
            _, handle, _ = setup(ctx, None, inject.get("tokenizer"), inject.get("text_loader"))
            hf = inject["model_factory"]() if "model_factory" in inject else handle.model(cfg.model.dtype)
            hf = hf.to("cpu")  # lm-eval only tokenises with it; vLLM scores
            try:
                acc = downstream_accuracy(hf, handle.tokenizer, TASKS, None, cfg.eval.downstream_batch_size,
                                          cfg.run.seed, score=vllm_scorer(cfg.eval.vllm_python, kept / "vllm" / "model",
                                                                          hf.config.max_position_embeddings))
                res.update({f"vllm_{k}": v for k, v in acc.items()})
            except Exception as e:  # noqa: BLE001 - the row keeps its other numbers
                res["vllm_accuracy_error"] = f"{type(e).__name__}: {e}"
            del hf
        res.update({"dir": r.get("dir"), "kept": str(kept), "wall_clock_s": time.time() - t0})
        rows.append(res)
        _write_csv(out_dir / "export_quality.csv", rows)
    cols = ["ppl_val", "vllm_ppl_val", "llamacpp_ppl_val", "downstream_acc_mean", "vllm_downstream_acc_mean",
            *[c for t in TASKS for c in (f"acc_{t}", f"vllm_acc_{t}")], "vllm_size_gb", "llamacpp_size_gb"]
    _summary(out_dir, "Quality of the exported files against the Hugging Face model", cfg, [
        "Rows: the stage-ablation rows without a KV step (Baseline, E1 quantization, E2 pruning, E4 both; pruning "
        f"share {ABLATION_PRUNE}), so Hugging Face, vLLM and llama.cpp run the same model. Hugging Face: the model in "
        "memory (simulated rounding). vLLM: the saved GPTQ (or FP16) file; its task accuracy is scored by vLLM on "
        "the same lm-eval questions and token ids as Hugging Face (full task sets). llama.cpp: the saved GGUF; its "
        "perplexity tool scores only the second half of each window, so its perplexity is compared between rows "
        "only. Columns without a prefix are Hugging Face.", "",
        "| model | row | " + " | ".join(cols) + " | error |", "|---|---|" + "---|" * (len(cols) + 1),
        *[f"| {r['model']} | {r['row']} | " + " | ".join(_f(r.get(c)) for c in cols) + " | "
          + "; ".join(str(v) for k, v in r.items() if k.endswith("error")) + " |" for r in rows]])
    return out_dir


def kvbench(run_id: str | None = None, export_dir: str | None = None, windows: list[list[int]] | None = None) -> Path:
    """Item 27: the two weight-only compressed models (export's kept files) at CONTEXTS x BATCHES, with each engine's
    16-bit and compressed KV cache: vLLM (fixed cache space; how many sequences fit, writing speed, peak memory) and
    llama.cpp (llama-batched-bench; writing speed, the cache it allocated)."""
    from sdf.data import eval_windows
    from sdf.eval import llamacpp
    from sdf.eval.vllm_backend import VLLMError
    from sdf.eval.worker import run_worker
    from sdf.run import start_run
    from sdf.stage0.run import setup

    cfg = _cfg("run3", run_id or RUN_IDS["kvbench"], **_llamacpp())
    _engines(cfg)
    ctx = start_run(cfg)
    out_dir = ctx.run_dir / "review"
    out_dir.mkdir(parents=True, exist_ok=True)
    src = Path(export_dir or os.environ.get("EXPORT_DIR") or
               Path(cfg.run.output_root) / RUN_IDS["export"] / "review") / "models"
    if windows is None:  # different wikitext-2 test passages for the sequences, so no two share a prompt
        _, handle, text_loader = setup(ctx)
        val, held = eval_windows(text_loader(cfg.eval.dataset, "test"), handle.tokenizer, max(CONTEXTS), None)
        windows = [w.tolist() for w in [*val, *held][:max(BATCHES)]]
    rows = []
    for name, row in BENCH_MODELS.items():
        kept = src / f"{name}_{row}"
        gguf = next((kept / "llamacpp").glob("*.gguf"), None)
        if not (kept / "vllm" / "model").is_dir() or gguf is None:
            raise SystemExit(f"no kept vLLM / GGUF files in {kept}: run export first")
        for label, vkv, lkv in BENCH_KV:
            base = {"model": name, "row": row, "kv_cache": label}
            with tempfile.TemporaryDirectory(prefix="sdf-kvbench-") as tmp:
                try:
                    r = run_worker(cfg.eval.vllm_python, "vllm_worker.py", {
                        "mode": "kvbench", "model_dir": str(kept / "vllm" / "model"), "kv_cache_dtype": vkv,
                        "contexts": list(CONTEXTS), "batches": list(BATCHES), "new_tokens": NEW_TOKENS,
                        "windows": windows, "kv_cache_memory_bytes": BENCH_CACHE_BYTES, "warmup": 1, "repeats": 3},
                        Path(tmp), VLLMError)
                    rows += [{**base, "engine": "vLLM", "kv_type": vkv, **x, "kv_cache_tokens": r["kv_cache_tokens"]}
                             for x in r["rows"]]
                except VLLMError as e:
                    rows.append({**base, "engine": "vLLM", "kv_type": vkv, "error": str(e)})
            lcfg = replace(cfg.eval, llamacpp_kv_cache_type=lkv)
            for c in CONTEXTS:
                for b in BATCHES:
                    one = {**base, "engine": "llama.cpp", "kv_type": lkv, "context": c, "batch": b,
                           "new_tokens": NEW_TOKENS}
                    try:
                        one.update(llamacpp.batched_bench(lcfg, gguf, c, b, NEW_TOKENS))
                    except RuntimeError as e:
                        one["error"] = str(e)
                    rows.append(one)
            _write_csv(out_dir / "kv_bench.csv", rows)
    cols = ["kv_needed_gb", "kv_cache_gb", "max_concurrency", "decode_tokens_per_s", "prefill_tokens_per_s",
            "peak_memory_gb"]
    _summary(out_dir, "KV cache at long contexts and several sequences", cfg, [
        f"Models: {', '.join(f'{n} ({r})' for n, r in BENCH_MODELS.items())} from {src}: weight-only quantization, "
        f"each final model's own pruning share, no KV step. Each of {len(BATCHES)} batch sizes x {len(CONTEXTS)} "
        f"contexts writes {NEW_TOKENS} tokens per sequence; every sequence reads a different wikitext-2 passage. "
        "TinyLlama was trained on at most 2048 tokens, so the 4096-token rows measure time and memory only (the "
        f"text written there is not meaningful). vLLM: fixed {BENCH_CACHE_BYTES / 2**30:g} GiB cache space; "
        "max_concurrency = how many sequences of that length fit in it; kv_needed_gb = the space this batch "
        "uses; decode = tokens per second of all sequences together after the prompts are read (1 warm-up, mean "
        "of 3). llama.cpp: llama-batched-bench with a context just big enough for the batch, flash attention on "
        "for both cache types; kv_cache_gb = the cache it allocated.", "",
        "| model | engine | KV cache | context | batch | " + " | ".join(cols) + " | error |",
        "|---|---|---|---|---|" + "---|" * (len(cols) + 1),
        *[f"| {r['model']} | {r['engine']} | {r['kv_type']} | {r.get('context', '')} | {r.get('batch', '')} | "
          + " | ".join(_f(r.get(c)) for c in cols) + f" | {r.get('error', '')} |" for r in rows]])
    return out_dir


def layers(run_id: str | None = None, inject: dict[str, Any] | None = None) -> Path:
    """Item 28: run 1 of the 22 Nov review with 3-bit rounding added: skip vs 4-bit vs 3-bit damage per layer."""
    return run1(run_id or RUN_IDS["layers"], inject, kinds=("skip", "w4", "w3"))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what not in RUN_IDS:
        sys.exit(__doc__)
    print(globals()[what](*(sys.argv[2:3])))
