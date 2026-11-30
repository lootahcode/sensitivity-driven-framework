"""Advisor feedback of 29 Nov 2026, items 26-28: vLLM scoring of exported files (vllm_worker "score" mode and
downstream_accuracy(score=...)), the long-context KV benchmark (vllm_worker "kvbench" mode, llamacpp.batched_bench),
3-bit layer damage, and scripts/advisor_20261129.py end to end on the toy model with stand-in engines."""

import copy
import csv
import importlib.util
import json
import math
import sys
import time
import types
from pathlib import Path

import pytest
import torch

from conftest import fake_texts
from sdf.config import EvalConfig
from sdf.eval import llamacpp, vllm_worker


def _lp(logprob, rank):
    return types.SimpleNamespace(logprob=logprob, rank=rank)


def test_prompt_ids_cut_from_the_left_and_keep_the_answer():
    assert vllm_worker.prompt_ids([1, 2, 3], [4, 5], 10) == ([1, 2, 3, 4, 5], 3)
    assert vllm_worker.prompt_ids([1, 2, 3], [4, 5], 4) == ([2, 3, 4, 5], 2)  # as lm-eval's HF wrapper cuts
    with pytest.raises(ValueError, match="does not fit"):
        vllm_worker.prompt_ids([1], [4, 5], 2)
    with pytest.raises(ValueError, match="no tokens"):
        vllm_worker.prompt_ids([1], [], 4)


def test_answer_score_sums_the_answer_tokens_only():
    ids = [7, 8, 9]
    lps = [None, {8: _lp(-1.0, 1), 3: _lp(-0.5, 1)}, {9: _lp(-2.0, 2), 1: _lp(-0.1, 1)}]
    assert vllm_worker.answer_score(ids, 1, lps) == (-3.0, False)
    assert vllm_worker.answer_score(ids, 2, lps) == (-2.0, False)
    assert vllm_worker.answer_score(ids[:2], 1, lps) == (-1.0, True)


def test_decode_tokens_per_s():
    assert vllm_worker.decode_tokens_per_s(8, 129, 3.0, 1.0) == pytest.approx(8 * 128 / 2.0)
    assert math.isnan(vllm_worker.decode_tokens_per_s(8, 1, 3.0, 1.0))
    assert math.isnan(vllm_worker.decode_tokens_per_s(8, 16, 1.0, 1.0))


class _FakeLLM:
    """Stand-in vLLM: a cache of 100 blocks of 16 tokens; every prompt token gets log-prob -1 at rank 1."""

    seen: dict = {}

    def __init__(self, **kw):
        _FakeLLM.seen = kw
        cc = types.SimpleNamespace(num_gpu_blocks=100, block_size=16)
        self.llm_engine = types.SimpleNamespace(vllm_config=types.SimpleNamespace(cache_config=cc))
        self.calls = []

    def generate(self, prompts, sp, use_tqdm=False):
        self.calls.append((len(prompts), sp.max_tokens))
        time.sleep(0.002 * sp.max_tokens)  # more tokens take longer, as on a real card
        return [types.SimpleNamespace(prompt_logprobs=[None] + [{t: _lp(-1.0, 1)} for t in p["prompt_token_ids"][1:]])
                for p in prompts]


@pytest.fixture
def fake_vllm(monkeypatch):
    sp = lambda **kw: types.SimpleNamespace(**kw)  # noqa: E731
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=_FakeLLM, SamplingParams=sp))
    for name, value in (("synchronize", None), ("reset_peak_memory_stats", None), ("max_memory_allocated", 3e9)):
        monkeypatch.setattr(torch.cuda, name, lambda *a, v=value: v)
    return _FakeLLM


def test_score_mode_returns_one_score_per_request(fake_vllm):
    out = vllm_worker.main({"mode": "score", "model_dir": "m", "max_len": 6, "gpu_memory_utilization": 0.5,
                            "requests": [[[1, 2], [3]], [[1, 2, 3, 4], [5, 6, 7]]]})
    assert out == {"scores": [[-1.0, True], [-3.0, True]]}
    assert fake_vllm.seen["max_model_len"] == 6 and fake_vllm.seen["enable_prefix_caching"] is False


def test_long_positions_raises_the_position_table_only_past_the_model(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"max_position_embeddings": 2048}))
    assert vllm_worker.long_positions(str(tmp_path), 2048) == {}
    assert vllm_worker.long_positions(str(tmp_path), 4232) == {"hf_overrides": {"max_position_embeddings": 4232}}
    (tmp_path / "config.json").write_text("{}")
    assert vllm_worker.long_positions(str(tmp_path), 4232) == {}


def test_kvbench_mode_measures_every_context_and_batch(fake_vllm, tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"max_position_embeddings": 16}))
    args = {"mode": "kvbench", "model_dir": str(tmp_path), "kv_cache_dtype": "fp8", "contexts": [8, 16], "batches": [1, 2],
            "new_tokens": 4, "windows": [list(range(16)), list(range(1, 17))], "kv_cache_memory_bytes": 1600,
            "warmup": 1, "repeats": 2, "gpu_memory_utilization": 0.5}
    out = vllm_worker.main(args)
    assert fake_vllm.seen["kv_cache_dtype"] == "fp8" and fake_vllm.seen["max_model_len"] == 16 + 4 + 8
    assert fake_vllm.seen["max_num_batched_tokens"] == 16 * 2  # the biggest batch's prompts in one step
    assert fake_vllm.seen["hf_overrides"] == {"max_position_embeddings": 28}  # 16 + 4 + 8 > the model's 16
    assert out["kv_cache_tokens"] == 1600.0 and out["kv_bytes_per_token"] == 1.0
    assert [(r["context"], r["batch"]) for r in out["rows"]] == [(8, 1), (8, 2), (16, 1), (16, 2)]
    r = out["rows"][-1]
    assert r["max_concurrency"] == 1600 // 20 and r["kv_needed_gb"] == pytest.approx(2 * 20 / 1e9)
    assert r["fits_in_cache"] and r["peak_memory_gb"] == 3.0
    assert r["prefill_tokens_per_s"] == pytest.approx(2 * 16 / r["prefill_s"])
    with pytest.raises(ValueError, match="windows"):
        vllm_worker.main({**args, "windows": [list(range(16))]})
    vllm_worker.main({**args, "kv_cache_dtype": "auto"})
    assert "kv_cache_dtype" not in fake_vllm.seen  # the 16-bit row runs vLLM's default cache


BENCH = """
main: n_kv_max = 5120, n_batch = 2048, n_ubatch = 512, flash_attn = 1, is_pp_shared = 0, n_gpu_layers = 99
llama_kv_cache: size =   40.00 MiB (  5120 cells,  22 layers,  8/8 seqs), K (q4_0):   20.00 MiB, V (q4_0):   20.00 MiB

|    PP |     TG |    B |   N_KV |   T_PP s | S_PP t/s |   T_TG s | S_TG t/s |      T s |    S t/s |
|-------|--------|------|--------|----------|----------|----------|----------|----------|----------|
|   512 |    128 |    8 |   5120 |    0.412 |  9941.75 |    1.234 |   829.82 |    1.646 |  3110.57 |
"""


def test_batched_bench_command_and_table(monkeypatch):
    seen = []
    monkeypatch.setattr(llamacpp, "_run", lambda cmd: seen.append([str(c) for c in cmd]) or BENCH)
    monkeypatch.setattr(llamacpp, "_exe", lambda cfg, name: name)
    out = llamacpp.batched_bench(EvalConfig(llamacpp_kv_cache_type="q4_0"), "m.gguf", 512, 8, 128)
    assert out == {"prefill_tokens_per_s": 9941.75, "decode_tokens_per_s": 829.82, "total_s": 1.646,
                   "kv_cache_gb": pytest.approx(40 * 2**20 / 1e9)}
    cmd = seen[0]
    assert cmd[0] == "llama-batched-bench" and cmd[cmd.index("-c") + 1] == str(8 * 640)
    assert [cmd[cmd.index(f) + 1] for f in ("-npp", "-ntg", "-npl", "-ctk", "-fa")] == ["512", "128", "8", "q4_0", "on"]
    llamacpp.batched_bench(EvalConfig(), "m.gguf", 512, 8, 128)
    assert "-ctk" not in seen[-1] and seen[-1][seen[-1].index("-fa") + 1] == "on"  # both cache types: flash on
    with pytest.raises(RuntimeError, match="asked"):
        llamacpp.batched_bench(EvalConfig(), "m.gguf", 512, 32, 128)
    monkeypatch.setattr(llamacpp, "_run", lambda cmd: "no table")
    with pytest.raises(RuntimeError, match="one result row"):
        llamacpp.batched_bench(EvalConfig(), "m.gguf", 512, 8, 128)


def _hf_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {w: i for i, w in enumerate(["<unk>", "<s>", "</s>", "the", "fox", "dog", "a", "b"])}
    t = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=t, unk_token="<unk>", bos_token="<s>", eos_token="</s>")


def test_downstream_accuracy_scores_hf_wrapper_token_ids_with_the_given_engine(tiny_llama, monkeypatch):
    """score= gets exactly the token ids lm-eval's Hugging Face wrapper makes for each question, and its answers are
    what lm-eval reads."""
    lm_eval = pytest.importorskip("lm_eval")
    HFLM = pytest.importorskip("lm_eval.models.huggingface").HFLM  # needs accelerate too
    from lm_eval.api.instance import Instance

    from sdf.eval import downstream

    tok = _hf_tokenizer()
    reqs = [("the fox", " dog"), ("the", " a b"), ("", "fox")]
    want = []
    ref = HFLM(pretrained=tiny_llama, tokenizer=tok, batch_size=1)
    for c, k in reqs:
        want.append(([ref.prefix_token_id], ref.tok_encode(k)) if not c else ref._encode_pair(c, k))

    def fake_eval(model, tasks, limit, **kw):
        res = model.loglikelihood([Instance("loglikelihood", {}, (c, k), i) for i, (c, k) in enumerate(reqs)])
        return {"results": {t: {"acc,none": float(res[0][0])} for t in tasks}}

    monkeypatch.setattr(lm_eval, "simple_evaluate", fake_eval)
    got = []
    out = downstream.downstream_accuracy(tiny_llama, tok, ["piqa"], None, 1, 0,
                                         score=lambda r: got.extend(r) or [(-float(i + 1), True) for i in range(len(r))])
    assert [tuple(map(list, x)) for x in got] == [tuple(map(list, x)) for x in want]
    assert out["acc_piqa"] == -1.0 and out["downstream_acc_mean"] == -1.0


def _script(monkeypatch, small_cfg):
    root = Path(__file__).parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(root))
    spec = importlib.util.spec_from_file_location("advisor_20261129", root / "advisor_20261129.py")
    A = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(A)
    over = lambda run, run_id, **o: small_cfg.with_overrides({"run.run_id": run_id, "eval.vllm_python": "stand-in",  # noqa: E731
                                                                **o})
    monkeypatch.setattr(A, "_cfg", over)
    sys.modules["review_20261122"]._cfg = over  # layers() goes through run 1 of that script
    monkeypatch.setenv("LLAMACPP_DIR", "stand-in")
    monkeypatch.setenv("LLAMACPP_CONVERT", "stand-in.py")
    monkeypatch.setattr(A, "TASKS", [])  # no lm-eval tasks in the tests
    monkeypatch.setattr(A, "FINALS", {"toy": {"sensitive_threshold": 0.5, "gptq_groupsize": 32, "calib_dataset": "c4",
                                              "calib_samples": 16, "stage1_method": "rtn",
                                              "stage2_method": "unstructured_prune", "stage3_method": "snapkv"}})
    return A


def test_advisor_script_end_to_end(small_cfg, tiny_llama, tokenizer, monkeypatch, tmp_path):
    from sdf.eval import downstream, vllm_backend
    from sdf.eval.keep import keep

    A = _script(monkeypatch, small_cfg)
    assert [(n, r) for n, r, _ in A.export_points()] == [("toy", "Baseline"), ("toy", "E1"), ("toy", "E2"), ("toy", "E4")]

    def fake_vllm_measure(model, tok, plan, val, held, cfg, *a, **k):
        d = tmp_path / "export" / "model"
        d.mkdir(parents=True, exist_ok=True)
        keep("vllm", d)
        return {"vllm_ppl_val": 9.0}

    def fake_lc_measure(model, tok, plan, val, held, cfg, *a):
        g = tmp_path / "q.gguf"
        g.write_text("gguf")
        keep("llamacpp", g)
        return {"llamacpp_ppl_val": 8.0}

    monkeypatch.setattr(vllm_backend, "measure", fake_vllm_measure)
    monkeypatch.setattr(llamacpp, "measure", fake_lc_measure)
    seen = []
    monkeypatch.setattr(downstream, "downstream_accuracy", lambda model, tok, tasks, limit, bs, seed, score:
                        seen.append(score) or {"downstream_acc_mean": 0.5})
    inject = dict(model_factory=lambda: copy.deepcopy(tiny_llama), tokenizer=tokenizer, text_loader=fake_texts)
    out = A.export(inject=inject)
    rows = list(csv.DictReader((out / "export_quality.csv").open(encoding="utf-8")))
    assert [r["row"] for r in rows] == ["Baseline", "E1", "E2", "E4"] and not [r for r in rows if r.get("error")]
    assert {r["vllm_downstream_acc_mean"] for r in rows} == {"0.5"} and len(seen) == 4
    assert rows[0]["stage1"] == "no_quant" and float(rows[2]["prune_share"]) > 0
    assert all(float(r["vllm_ppl_val"]) == 9.0 and float(r["llamacpp_ppl_val"]) == 8.0 for r in rows)
    assert (out / "models" / "toy_E4" / "vllm" / "model").is_dir() and (out / "summary.md").exists()

    # kvbench on the kept files
    monkeypatch.setattr(A, "BENCH_MODELS", {"toy": "E4"})
    monkeypatch.setattr(A, "CONTEXTS", (4, 8))
    monkeypatch.setattr(A, "BATCHES", (1, 2))
    calls = []

    def fake_worker(py, script, args, d, err):
        calls.append(args)
        if args["contexts"] == [8] and args["kv_cache_dtype"] == "fp8":  # one vLLM run failing
            raise vllm_backend.VLLMError("vllm_worker failed (-6): CUDA error")
        return {"rows": [{"context": c, "batch": b, "decode_tokens_per_s": 1.0} for c in args["contexts"]
                         for b in args["batches"]],
                "kv_cache_tokens": 2.0 if args["kv_cache_dtype"] == "fp8" else 1.0}

    monkeypatch.setattr("sdf.eval.worker.run_worker", fake_worker)
    monkeypatch.setattr(llamacpp, "batched_bench", lambda cfg, g, c, b, n: {"kv_cache_gb": 0.1 if
                                                                            cfg.llamacpp_kv_cache_type == "q4_0" else 0.4})
    kv = A.kvbench(export_dir=str(out), windows=[[1] * 8, [2] * 8])
    krows = list(csv.DictReader((kv / "kv_bench.csv").open(encoding="utf-8")))
    # one vLLM per context, so the failed one loses only its own rows
    assert [(c["kv_cache_dtype"], c["contexts"]) for c in calls] == [("auto", [4]), ("auto", [8]), ("fp8", [4]),
                                                                       ("fp8", [8])] and calls[0]["mode"] == "kvbench"
    want = [(e, t, c, b) for v, l in (("auto", "f16"), ("fp8", "q4_0")) for e, t in (("vLLM", v), ("llama.cpp", l))
            for c in ("4", "8") for b in ("1", "2")]
    want[want.index(("vLLM", "fp8", "8", "1")):want.index(("vLLM", "fp8", "8", "2")) + 1] = [("vLLM", "fp8", "8", "")]
    assert [(r["engine"], r["kv_type"], r["context"], r["batch"]) for r in krows] == want
    assert [r["error"] for r in krows if r.get("error")] == ["vllm_worker failed (-6): CUDA error"]
    assert {r["kv_cache_gb"] for r in krows if r["kv_type"] == "q4_0"} == {"0.1"}
    with pytest.raises(SystemExit, match="run export first"):
        A.kvbench(export_dir=str(tmp_path / "nothing"), windows=[[1] * 8, [2] * 8])

    from sdf.review import DAMAGE

    assert "w3" not in DAMAGE  # run 1's default columns are unchanged
    lay = A.layers(inject=inject)
    damage = list(csv.DictReader((lay / "layer_damage.csv").open(encoding="utf-8")))
    assert {"skip_val", "w4_val", "w3_val"} <= set(damage[0]) and "prune25_wanda_val" not in damage[0]
    pairs = {(r["a"], r["b"]) for r in csv.DictReader((lay / "spearman.csv").open(encoding="utf-8"))}
    assert pairs == {("skip", "w4"), ("skip", "w3"), ("w4", "w3")}
    assert json.loads((lay / "config.json").read_text())["run"]["run_id"] == A.RUN_IDS["layers"]


def test_advisor_script_refuses_without_both_engines(small_cfg, monkeypatch):
    A = _script(monkeypatch, small_cfg)
    monkeypatch.delenv("LLAMACPP_DIR", raising=False)
    with pytest.raises(SystemExit, match="both engines"):
        A.export()
    with pytest.raises(SystemExit, match="both engines"):
        A.kvbench()
