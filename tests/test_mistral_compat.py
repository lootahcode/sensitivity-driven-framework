"""Every technique the Mistral-7B search may pick (main.py SEARCH_STAGE1/2/3) builds and measures a chained model on a
tiny random MistralForCausalLM (Mohammad, 2026-11-30: "try mistral7b full framework"). Hugging Face only: vLLM is
checked on the GPU suite."""

import copy
import math
import sys
from pathlib import Path

import pytest
import torch
from transformers import MistralConfig, MistralForCausalLM

from conftest import fake_texts
from sdf.run import start_run
from sdf.search import evaluate, technique_space

sys.path.insert(0, str(Path(__file__).parents[1]))
import main  # noqa: E402

STAGE1 = [m for m in main.SEARCH_STAGE1 + main.SEARCH_EXTRA_STAGE1 if not m.startswith("bitsandbytes")]  # GPU only


@pytest.fixture(scope="module")
def tiny_mistral():
    torch.manual_seed(0)
    return MistralForCausalLM(MistralConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                                            num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                            max_position_embeddings=128, sliding_window=None))


def _run(small_cfg, tiny_mistral, tokenizer, s1, s2, s3):
    cfg = small_cfg.with_overrides({"search.stage1_methods": [s1], "search.stage2_methods": [s2],
                                    "search.stage3_methods": [s3], "search.joint_plan": False,
                                    "search.objectives": ["ppl_val", "decode_ms_per_token_mean"]})
    point = technique_space(cfg).make({"calib_samples": 16, "prune_ratio_aggressive": 0.2, "sensitive_threshold": 0.8,
                                       "gptq_groupsize": 32})
    r = evaluate(start_run(cfg), point, model_factory=lambda: copy.deepcopy(tiny_mistral), tokenizer=tokenizer,
                 text_loader=fake_texts)
    assert "error" not in r and not r.get("errors"), r.get("error") or r.get("errors")
    assert math.isfinite(r["metrics"]["ppl_val"])
    return r


@pytest.mark.parametrize("s1", STAGE1)
def test_every_stage1_technique_on_mistral(small_cfg, tiny_mistral, tokenizer, s1):
    _run(small_cfg, tiny_mistral, tokenizer, s1, "unstructured_prune", "none")


@pytest.mark.parametrize("s2", main.SEARCH_STAGE2)
@pytest.mark.parametrize("s3", main.SEARCH_STAGE3)
def test_every_pruning_and_kv_technique_on_mistral(small_cfg, tiny_mistral, tokenizer, s2, s3):
    _run(small_cfg, tiny_mistral, tokenizer, "rtn", s2, s3)
