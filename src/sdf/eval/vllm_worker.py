"""Runs inside the Python that has vLLM installed (Linux; see eval.vllm_python): perplexity, speed and weight memory
of one saved checkpoint (compressed-tensors, GPTQ or FP16); with args "mode" "score" or "kvbench", the functions of those names instead.
Usage: python vllm_worker.py <args.json>; prints one JSON line."""

from __future__ import annotations

import json
import math
import os
import re
import statistics
import sys
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")  # the model runs in this process, so memory is readable


def memory_share(free: float, total: float, cap: float = 0.92, margin: float = 0.02) -> float:
    """The share of the card vLLM may claim when it starts: what is free now minus a margin, at most vLLM's default
    0.92. vLLM refuses to start when less than that share is free, and the framework process, other backends or
    Stage 0 may still hold some of the card (on a 40 GB A100 0.92 left 3 GB for everything else). The KV cache has
    a fixed size (kv_cache_memory_bytes), so the share changes no measured number."""
    share = min(cap, free / total - margin)
    if share <= 0:
        raise RuntimeError(f"only {free / 1e9:.2f} of {total / 1e9:.2f} GB of GPU memory free; vLLM cannot start")
    return share


KV_BYTES = 1 << 30  # the KV-cache space vLLM reserves unless args say otherwise (see main)


def _timed(llm, prompts: list, new: int, warmup: int, repeats: int) -> list[float]:
    """Seconds per llm.generate of `prompts` writing `new` tokens each, `repeats` times after `warmup` runs."""
    import torch
    from vllm import SamplingParams

    sp = SamplingParams(max_tokens=new, temperature=0, ignore_eos=True)
    for _ in range(warmup):
        llm.generate(prompts, sp, use_tqdm=False)
    ts = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        llm.generate(prompts, sp, use_tqdm=False)
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return ts


def _llm(args: dict, max_len: int, **extra):
    """vLLM on args["model_dir"] at FP16 with a fixed-size KV cache (args kv_cache_memory_bytes, default 1 GiB) and
    prefix caching off; `extra` goes to LLM() as is."""
    import torch
    from vllm import LLM

    share = args.get("gpu_memory_utilization")
    share = memory_share(*torch.cuda.mem_get_info()) if share is None else share
    return LLM(model=args["model_dir"], dtype="float16", max_model_len=max_len, seed=0, enable_prefix_caching=False,
               kv_cache_memory_bytes=args.get("kv_cache_memory_bytes", KV_BYTES), gpu_memory_utilization=share,
               **extra)


def prompt_ids(context: list[int], answer: list[int], max_len: int) -> tuple[list[int], int]:
    """(the token ids vLLM reads, where the answer starts in them): context + answer, cut from the left to
    `max_len` (lm-eval's Hugging Face wrapper keeps one token more, as it never reads the last one; the four tasks
    come nowhere near 2048 tokens). The answer must keep at least one token before it."""
    if not answer:
        raise ValueError("an answer with no tokens")
    ids = (context + answer)[-max_len:]
    start = len(ids) - len(answer)
    if start < 1:
        raise ValueError(f"an answer of {len(answer)} tokens does not fit in {max_len} tokens after a context token")
    return ids, start


def answer_score(ids: list[int], start: int, logprobs: list) -> tuple[float, bool]:
    """Sum of the answer tokens' log-probabilities and whether each was the most likely token (rank 1), from vLLM's
    prompt_logprobs (one {token id: Logprob} per position; position 0 has none)."""
    total, greedy = 0.0, True
    for i in range(start, len(ids)):
        lp = logprobs[i][ids[i]]
        total += lp.logprob
        greedy = greedy and lp.rank == 1
    return total, greedy


def score(args: dict) -> dict:
    """Mode "score" (advisor feedback 2026-11-29, task accuracy of the exported file): the log-probability of each
    multiple-choice answer, args requests [[context ids, answer ids], ...] (downstream_accuracy(score=...) builds
    them with lm-eval), max_len the model's longest sequence."""
    from vllm import SamplingParams

    llm = _llm(args, args["max_len"])
    prepared = [prompt_ids(c, k, args["max_len"]) for c, k in args["requests"]]
    res = llm.generate([{"prompt_token_ids": ids} for ids, _ in prepared],
                       SamplingParams(max_tokens=1, prompt_logprobs=1, temperature=0), use_tqdm=False)
    return {"scores": [list(answer_score(ids, start, r.prompt_logprobs)) for (ids, start), r in zip(prepared, res)]}


def decode_tokens_per_s(batch: int, new_tokens: int, full_s: float, prefill_s: float) -> float:
    """Tokens written per second after the prompts are read: the `new_tokens` - 1 steps after the first token, for
    every sequence, over the time a full run takes beyond a prefill-only run (one token)."""
    if new_tokens < 2 or full_s <= prefill_s:
        return float("nan")
    return batch * (new_tokens - 1) / (full_s - prefill_s)


def long_positions(model_dir: str, max_len: int) -> dict:
    """LLM() arguments for sequences longer than the model's max_position_embeddings: vLLM sizes its rotary-position
    table from that number, so a position past it indexes outside the table (Colab, 2026-11-30: a CUDA device-side
    assert in every 4096-token run). The table is built to max_len instead, with the same rotary formula; {} when
    the model is long enough."""
    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
        trained = json.load(f).get("max_position_embeddings")
    return {"hf_overrides": {"max_position_embeddings": max_len}} if trained and max_len > trained else {}


def kvbench(args: dict) -> dict:
    """Mode "kvbench" (advisor feedback 2026-11-29): speed and cache use for every (context, batch) of args contexts
    x batches, writing new_tokens per sequence, at args kv_cache_dtype. args windows: at least max(batches) different
    token lists of at least max(contexts) tokens (no two sequences share a prompt). Contexts above the model's trained
    length (TinyLlama: 2048) are allowed (VLLM_ALLOW_LONG_MAX_MODEL_LEN, and max_position_embeddings raised, see
    long_positions): the text written there is not meaningful, but the time and memory are what a cache of that many
    tokens costs."""
    import torch

    os.environ.setdefault("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")  # read when the engine checks max_model_len
    ctxs, batches, new, wins = list(args["contexts"]), list(args["batches"]), args["new_tokens"], args["windows"]
    if len(wins) < max(batches) or min(len(w) for w in wins) < max(ctxs):
        raise ValueError(f"need {max(batches)} windows of {max(ctxs)} tokens, got {len(wins)} of at least "
                         f"{min(len(w) for w in wins)}")
    extra = {"kv_cache_dtype": args["kv_cache_dtype"]} if args.get("kv_cache_dtype", "auto") != "auto" else {}
    # every batch's prompts in one step, so no sequence starts writing while others are still reading (the decode
    # time would then hide inside the prefill time and the speed read too high)
    max_len = max(ctxs) + new + 8
    llm = _llm(args, max_len, max_num_seqs=max(256, max(batches)),
               max_num_batched_tokens=max(ctxs) * max(batches), **long_positions(args["model_dir"], max_len), **extra)
    cc = llm.llm_engine.vllm_config.cache_config
    capacity = float(cc.num_gpu_blocks * cc.block_size)
    per_token = args.get("kv_cache_memory_bytes", KV_BYTES) / capacity
    rows = []
    for c in ctxs:
        for b in batches:
            prompts = [{"prompt_token_ids": w[:c]} for w in wins[:b]]
            torch.cuda.reset_peak_memory_stats()
            pre = _timed(llm, prompts, 1, args["warmup"], args["repeats"])
            full = _timed(llm, prompts, new, args["warmup"], args["repeats"])
            dec = [decode_tokens_per_s(b, new, f, p) for f, p in zip(full, pre)]
            rows.append({"context": c, "batch": b, "new_tokens": new, "kv_needed_gb": b * (c + new) * per_token / 1e9,
                         "fits_in_cache": b * (c + new) <= capacity, "max_concurrency": int(capacity // (c + new)),
                         "prefill_s": statistics.fmean(pre), "prefill_tokens_per_s": b * c / statistics.fmean(pre),
                         "total_s": statistics.fmean(full),
                         "decode_tokens_per_s": statistics.fmean(dec),
                         "decode_tokens_per_s_std": statistics.stdev(dec) if len(dec) > 1 else 0.0,
                         "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9})
    return {"rows": rows, "kv_cache_tokens": capacity, "kv_bytes_per_token": per_token}


def main(args: dict) -> dict:
    if args.get("mode") in ("score", "kvbench"):
        return globals()[args["mode"]](args)
    # the latency prompt is cut from the first perplexity window: check before loading the model
    if args.get("val") and len(args["val"][0]) < args["prompt_len"]:
        raise ValueError(f"latency prompt of {args['prompt_len']} tokens is longer than an eval window "
                         f"({len(args['val'][0])}); raise eval.seq_len or lower eval.latency_prompt_len")
    import torch
    from vllm import SamplingParams

    # A fixed KV-cache size instead of a share of the card: vLLM reserves the whole KV cache up front, so with
    # gpu_memory_utilization the peak memory measured the card (33 GB on an A100 at 0.4), not the model.
    kv_bytes = args.get("kv_cache_memory_bytes", KV_BYTES)
    # WxAy rows: Humming kernels, and no torch.compile / CUDA graphs (enforce_eager): compiling a model with
    # 4-bit activation rounding fails inside Humming (RecursionError in humming/device.py, vLLM 0.31). So these
    # rows' speed is not comparable with the compiled weight-only rows; their perplexity is.
    extra = {"linear_backend": args["linear_backend"], "enforce_eager": True} if args.get("linear_backend") else {}
    if args.get("kv_cache_dtype", "auto") != "auto":  # vLLM's own KV-cache storage (eval.vllm_kv_cache_dtype)
        extra["kv_cache_dtype"] = args["kv_cache_dtype"]
    # long enough for the perplexity windows and the latency prompt + new tokens; prefix caching off, or every timed
    # prefill after the first reads the repeated prompt from the cache and measures about one decode step
    llm = _llm(args, max(args["seq_len"], args["prompt_len"] + args["decode_tokens"]) + 8, **extra)
    out: dict = {}
    try:  # how many words the fixed-size cache holds: fewer bits per word, more words in the same bytes
        cc = llm.llm_engine.vllm_config.cache_config
        out["vllm_kv_cache_tokens"] = float(cc.num_gpu_blocks * cc.block_size)
    except Exception as e:  # noqa: BLE001 - engine internals differ between vLLM versions
        out["vllm_kv_cache_tokens_error"] = repr(e)
    if extra.get("linear_backend"):  # a layer whose activations should be rounded must run on a kernel that does it, or the row is wrong
        def rounding(m):
            return sorted((n, type(getattr(mod.scheme, "kernel", None)).__name__) for n, mod in m.named_modules()
                          if hasattr(mod, "_humming_input_quant_config"))
        found = sum(llm.apply_model(rounding), [])
        wrong = [f"{n}: {k}" for n, k in found if "Humming" not in k]
        if wrong:
            raise RuntimeError(f"activation rounding not on a Humming kernel: {', '.join(wrong[:5])}")
        layers = sorted({int(re.search(r"layers\.(\d+)\.", n).group(1)) for n, _ in found})
        if layers != sorted(args["act_layers"]):  # vLLM read the config as weight-only somewhere
            raise RuntimeError(f"vLLM rounds the activations of layers {layers}, the plan of {args['act_layers']}")
    try:
        out["vllm_weight_memory_gb"] = sum(llm.apply_model(
            lambda m: sum(t.numel() * t.element_size() for t in list(m.parameters()) + list(m.buffers())))) / 1e9
    except Exception as e:  # apply_model differs between vLLM versions
        out["vllm_weight_memory_error"] = repr(e)

    def nll(windows: list[list[int]]) -> float:
        res = llm.generate([{"prompt_token_ids": w} for w in windows],
                           SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0), use_tqdm=False)
        total = n = 0
        for w, r in zip(windows, res):
            for tok, lp in zip(w[1:], r.prompt_logprobs[1:]):
                total -= lp[tok].logprob
                n += 1
        return math.exp(total / n)

    for name in ("val", "heldout"):
        out[f"vllm_ppl_{name}"] = nll(args[name])

    def timed(prompt_len: int, new: int) -> list[float]:
        return _timed(llm, [{"prompt_token_ids": args["val"][0][:prompt_len]}], new, args["warmup"], args["repeats"])

    prefill = [t * 1e3 for t in timed(args["prompt_len"], 1)]
    full = [t * 1e3 for t in timed(args["prompt_len"], args["decode_tokens"])]
    # decode per token from the i-th prefill and i-th full run; the std lets the report treat a difference within it
    # as a tie
    decode = ([(f - p) / (args["decode_tokens"] - 1) for f, p in zip(full, prefill)]
              if args["decode_tokens"] > 1 else [float("nan")])
    for name, ts in (("prefill_ms", prefill), ("decode_ms_per_token", decode)):
        out[f"vllm_{name}"] = statistics.fmean(ts)
        out[f"vllm_{name}_std"] = statistics.stdev(ts) if len(ts) > 1 else 0.0
    out["vllm_peak_memory_gb"] = torch.cuda.max_memory_allocated() / 1e9
    out["vllm_kv_cache_reserved_gb"] = kv_bytes / 1e9
    return out


if __name__ == "__main__":
    print(json.dumps(main(json.load(open(sys.argv[1])))))
