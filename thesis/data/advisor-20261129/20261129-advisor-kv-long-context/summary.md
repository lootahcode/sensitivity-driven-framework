# KV cache at long contexts and several sequences

Commit 3bde8ff4b7c963907200bd47ef34602c2a6e7670; model TinyLlama/TinyLlama-1.1B-Chat-v1.0; seed 0; written 2026-11-30 03:13:54 UTC.

Models: rtn_snapkv (E1), omniquant_infinigen (E4) from /content/thesis_compression/results/20261129-advisor-export-quality/review/models: weight-only quantization, each final model's own pruning share, no KV step. Each of 3 batch sizes x 3 contexts writes 128 tokens per sequence; every sequence reads a different wikitext-2 passage. TinyLlama was trained on at most 2048 tokens, so the 4096-token rows measure time and memory only (the text written there is not meaningful). vLLM: fixed 4 GiB cache space; max_concurrency = how many sequences of that length fit in it; kv_needed_gb = the part of it this batch uses (llama.cpp: kv_cache_gb, the cache it allocated); every batch's prompts are read in one step; decode = tokens per second of all sequences together after the prompts are read (1 warm-up, mean of 3). llama.cpp: llama-batched-bench with a context just big enough for the batch, flash attention on for both cache types; kv_cache_gb = the cache it allocated.

| model | engine | KV cache | context | batch | kv_needed_gb | kv_cache_gb | max_concurrency | decode_tokens_per_s | prefill_tokens_per_s | peak_memory_gb | error |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rtn_snapkv | vLLM | auto | 512 | 1 | 0.01442 |  | 297 | 496.6 | 3.587e+04 | 5.291 |  |
| rtn_snapkv | vLLM | auto | 512 | 8 | 0.1153 |  | 297 | 3575 | 6.412e+04 | 5.48 |  |
| rtn_snapkv | vLLM | auto | 512 | 32 | 0.4614 |  | 297 | 1.115e+04 | 6.77e+04 | 6.046 |  |
| rtn_snapkv | vLLM | auto | 2048 | 1 | 0.04902 |  | 87 | 503.4 | 4.66e+04 | 5.387 |  |
| rtn_snapkv | vLLM | auto | 2048 | 8 | 0.3922 |  | 87 | 3251 | 6.573e+04 | 6.048 |  |
| rtn_snapkv | vLLM | auto | 2048 | 32 | 1.569 |  | 87 | 8557 | 6.61e+04 | 8.313 |  |
| rtn_snapkv | vLLM | auto | 4096 | 1 | 0.09516 |  | 45 | 479.1 | 5.542e+04 | 5.483 |  |
| rtn_snapkv | vLLM | auto | 4096 | 8 | 0.7613 |  | 45 | 2916 | 6.202e+04 | 6.805 |  |
| rtn_snapkv | vLLM | auto | 4096 | 32 | 3.045 |  | 45 | 6681 | 6.197e+04 | 11.33 |  |
| rtn_snapkv | llama.cpp | f16 | 512 | 1 |  | 0.0173 |  | 416 | 4122 |  |  |
| rtn_snapkv | llama.cpp | f16 | 512 | 8 |  | 0.1384 |  | 2754 | 1.828e+04 |  |  |
| rtn_snapkv | llama.cpp | f16 | 512 | 32 |  | 0.5536 |  | 4554 | 2.239e+04 |  |  |
| rtn_snapkv | llama.cpp | f16 | 2048 | 1 |  | 0.0519 |  | 456 | 1.37e+04 |  |  |
| rtn_snapkv | llama.cpp | f16 | 2048 | 8 |  | 0.4152 |  | 2520 | 2.166e+04 |  |  |
| rtn_snapkv | llama.cpp | f16 | 2048 | 32 |  | 1.661 |  | 4112 | 2.323e+04 |  |  |
| rtn_snapkv | llama.cpp | f16 | 4096 | 1 |  | 0.09804 |  | 442.8 | 1.691e+04 |  |  |
| rtn_snapkv | llama.cpp | f16 | 4096 | 8 |  | 0.7843 |  | 2265 | 2.168e+04 |  |  |
| rtn_snapkv | llama.cpp | f16 | 4096 | 32 |  | 3.137 |  | 3523 | 2.259e+04 |  |  |
| rtn_snapkv | vLLM | fp8 | 512 | 1 | 0.007209 |  | 595 | 390 | 3.318e+04 | 6.139 |  |
| rtn_snapkv | vLLM | fp8 | 512 | 8 | 0.05767 |  | 595 | 2886 | 6.231e+04 | 6.328 |  |
| rtn_snapkv | vLLM | fp8 | 512 | 32 | 0.2307 |  | 595 | 9469 | 6.735e+04 | 6.894 |  |
| rtn_snapkv | vLLM | fp8 | 2048 | 1 | 0.02451 |  | 175 | 387.6 | 4.397e+04 | 7.845 |  |
| rtn_snapkv | vLLM | fp8 | 2048 | 8 | 0.1961 |  | 175 | 2791 | 6.387e+04 | 8.506 |  |
| rtn_snapkv | vLLM | fp8 | 2048 | 32 | 0.7843 |  | 175 | 9224 | 6.477e+04 | 10.77 |  |
| rtn_snapkv | vLLM | fp8 | 4096 | 1 | 0.04758 |  | 90 | 396.8 | 4.542e+04 | 10.09 |  |
| rtn_snapkv | vLLM | fp8 | 4096 | 8 | 0.3806 |  | 90 | 2825 | 5.825e+04 | 11.41 |  |
| rtn_snapkv | vLLM | fp8 | 4096 | 32 | 1.523 |  | 90 | 7649 | 5.847e+04 | 15.94 |  |
| rtn_snapkv | llama.cpp | q4_0 | 512 | 1 |  | 0.004865 |  | 416.7 | 5652 |  |  |
| rtn_snapkv | llama.cpp | q4_0 | 512 | 8 |  | 0.03892 |  | 2276 | 1.771e+04 |  |  |
| rtn_snapkv | llama.cpp | q4_0 | 512 | 32 |  | 0.1557 |  | 3698 | 2.136e+04 |  |  |
| rtn_snapkv | llama.cpp | q4_0 | 2048 | 1 |  | 0.0146 |  | 415.6 | 1.31e+04 |  |  |
| rtn_snapkv | llama.cpp | q4_0 | 2048 | 8 |  | 0.1168 |  | 1833 | 2.057e+04 |  |  |
| rtn_snapkv | llama.cpp | q4_0 | 2048 | 32 |  | 0.4671 |  | 2676 | 2.204e+04 |  |  |
| rtn_snapkv | llama.cpp | q4_0 | 4096 | 1 |  | 0.02758 |  | 388.4 | 1.601e+04 |  |  |
| rtn_snapkv | llama.cpp | q4_0 | 4096 | 8 |  | 0.2206 |  | 1481 | 2.077e+04 |  |  |
| rtn_snapkv | llama.cpp | q4_0 | 4096 | 32 |  | 0.8824 |  | 1960 | 2.137e+04 |  |  |
| omniquant_infinigen | vLLM | auto | 512 | 1 | 0.01442 |  | 297 | 492.6 | 3.771e+04 | 5.241 |  |
| omniquant_infinigen | vLLM | auto | 512 | 8 | 0.1153 |  | 297 | 3546 | 6.923e+04 | 5.429 |  |
| omniquant_infinigen | vLLM | auto | 512 | 32 | 0.4614 |  | 297 | 1.122e+04 | 7.317e+04 | 5.995 |  |
| omniquant_infinigen | vLLM | auto | 2048 | 1 | 0.04902 |  | 87 | 492.4 | 5.004e+04 | 5.336 |  |
| omniquant_infinigen | vLLM | auto | 2048 | 8 | 0.3922 |  | 87 | 3283 | 7.093e+04 | 5.997 |  |
| omniquant_infinigen | vLLM | auto | 2048 | 32 | 1.569 |  | 87 | 8816 | 7.17e+04 | 8.262 |  |
| omniquant_infinigen | vLLM | auto | 4096 | 1 | 0.09516 |  | 45 | 502 | 5.277e+04 | 5.432 |  |
| omniquant_infinigen | vLLM | auto | 4096 | 8 | 0.7613 |  | 45 | 2941 | 6.69e+04 | 6.754 |  |
| omniquant_infinigen | vLLM | auto | 4096 | 32 | 3.045 |  | 45 | 6742 | 6.697e+04 | 11.28 |  |
| omniquant_infinigen | llama.cpp | f16 | 512 | 1 |  | 0.0173 |  | 403.8 | 5661 |  |  |
| omniquant_infinigen | llama.cpp | f16 | 512 | 8 |  | 0.1384 |  | 2766 | 1.822e+04 |  |  |
| omniquant_infinigen | llama.cpp | f16 | 512 | 32 |  | 0.5536 |  | 4780 | 2.242e+04 |  |  |
| omniquant_infinigen | llama.cpp | f16 | 2048 | 1 |  | 0.0519 |  | 457.3 | 1.349e+04 |  |  |
| omniquant_infinigen | llama.cpp | f16 | 2048 | 8 |  | 0.4152 |  | 2527 | 2.144e+04 |  |  |
| omniquant_infinigen | llama.cpp | f16 | 2048 | 32 |  | 1.661 |  | 4124 | 2.303e+04 |  |  |
| omniquant_infinigen | llama.cpp | f16 | 4096 | 1 |  | 0.09804 |  | 443.2 | 1.665e+04 |  |  |
| omniquant_infinigen | llama.cpp | f16 | 4096 | 8 |  | 0.7843 |  | 2275 | 2.176e+04 |  |  |
| omniquant_infinigen | llama.cpp | f16 | 4096 | 32 |  | 3.137 |  | 3501 | 2.238e+04 |  |  |
| omniquant_infinigen | vLLM | fp8 | 512 | 1 | 0.007209 |  | 595 | 379.6 | 3.556e+04 | 6.088 |  |
| omniquant_infinigen | vLLM | fp8 | 512 | 8 | 0.05767 |  | 595 | 2828 | 6.727e+04 | 6.277 |  |
| omniquant_infinigen | vLLM | fp8 | 512 | 32 | 0.2307 |  | 595 | 9372 | 7.283e+04 | 6.843 |  |
| omniquant_infinigen | vLLM | fp8 | 2048 | 1 | 0.02451 |  | 175 | 387.1 | 4.626e+04 | 7.794 |  |
| omniquant_infinigen | vLLM | fp8 | 2048 | 8 | 0.1961 |  | 175 | 2813 | 6.855e+04 | 8.455 |  |
| omniquant_infinigen | vLLM | fp8 | 2048 | 32 | 0.7843 |  | 175 | 9150 | 6.998e+04 | 10.72 |  |
| omniquant_infinigen | vLLM | fp8 | 4096 | 1 | 0.04758 |  | 90 | 401.3 | 4.69e+04 | 10.04 |  |
| omniquant_infinigen | vLLM | fp8 | 4096 | 8 | 0.3806 |  | 90 | 2859 | 6.226e+04 | 11.36 |  |
| omniquant_infinigen | vLLM | fp8 | 4096 | 32 | 1.523 |  | 90 | 7817 | 6.28e+04 | 15.89 |  |
| omniquant_infinigen | llama.cpp | q4_0 | 512 | 1 |  | 0.004865 |  | 393.7 | 5552 |  |  |
| omniquant_infinigen | llama.cpp | q4_0 | 512 | 8 |  | 0.03892 |  | 2283 | 1.758e+04 |  |  |
| omniquant_infinigen | llama.cpp | q4_0 | 512 | 32 |  | 0.1557 |  | 3693 | 2.136e+04 |  |  |
| omniquant_infinigen | llama.cpp | q4_0 | 2048 | 1 |  | 0.0146 |  | 417.1 | 1.296e+04 |  |  |
| omniquant_infinigen | llama.cpp | q4_0 | 2048 | 8 |  | 0.1168 |  | 1845 | 2.045e+04 |  |  |
| omniquant_infinigen | llama.cpp | q4_0 | 2048 | 32 |  | 0.4671 |  | 2682 | 2.192e+04 |  |  |
| omniquant_infinigen | llama.cpp | q4_0 | 4096 | 1 |  | 0.02758 |  | 389.7 | 1.599e+04 |  |  |
| omniquant_infinigen | llama.cpp | q4_0 | 4096 | 8 |  | 0.2206 |  | 1484 | 2.069e+04 |  |  |
| omniquant_infinigen | llama.cpp | q4_0 | 4096 | 32 |  | 0.8824 |  | 1967 | 2.141e+04 |  |  |
