# KV cache at long contexts and several sequences

Commit 9c608a80f2f6dade1b9423d1792744ed45ff7bf4; model TinyLlama/TinyLlama-1.1B-Chat-v1.0; seed 0; written 2026-11-30 00:33:45 UTC.

Models: rtn_snapkv (E1), omniquant_infinigen (E4) from /content/thesis_compression/results/20261129-advisor-export-quality/review/models: weight-only quantization, each final model's own pruning share, no KV step. Each of 3 batch sizes x 3 contexts writes 128 tokens per sequence; every sequence reads a different wikitext-2 passage. TinyLlama was trained on at most 2048 tokens, so the 4096-token rows measure time and memory only (the text written there is not meaningful). vLLM: fixed 4 GiB cache space; max_concurrency = how many sequences of that length fit in it; kv_needed_gb = the part of it this batch uses (llama.cpp: kv_cache_gb, the cache it allocated); every batch's prompts are read in one step; decode = tokens per second of all sequences together after the prompts are read (1 warm-up, mean of 3). llama.cpp: llama-batched-bench with a context just big enough for the batch, flash attention on for both cache types; kv_cache_gb = the cache it allocated.

| model | engine | KV cache | context | batch | kv_needed_gb | kv_cache_gb | max_concurrency | decode_tokens_per_s | prefill_tokens_per_s | peak_memory_gb | error |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rtn_snapkv | vLLM | auto |  |  |  |  |  |  |  |  | vllm_worker failed (-6): frame #0: c10::Error::Error(c10::SourceLocation, std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> >) + 0x9d (0x7d8060563bfd in /content/vllm-venv/lib/python3.12/site-packages/torch/lib/libc10.so) |
| rtn_snapkv | llama.cpp | f16 | 512 | 1 |  | 0.0173 |  | 469.8 | 6271 |  |  |
| rtn_snapkv | llama.cpp | f16 | 512 | 8 |  | 0.1384 |  | 2745 | 1.844e+04 |  |  |
| rtn_snapkv | llama.cpp | f16 | 512 | 32 |  | 0.5536 |  | 4786 | 2.259e+04 |  |  |
| rtn_snapkv | llama.cpp | f16 | 2048 | 1 |  | 0.0519 |  | 456.8 | 1.38e+04 |  |  |
| rtn_snapkv | llama.cpp | f16 | 2048 | 8 |  | 0.4152 |  | 2524 | 2.182e+04 |  |  |
| rtn_snapkv | llama.cpp | f16 | 2048 | 32 |  | 1.661 |  | 4077 | 2.322e+04 |  |  |
| rtn_snapkv | llama.cpp | f16 | 4096 | 1 |  | 0.09804 |  | 439.5 | 1.69e+04 |  |  |
| rtn_snapkv | llama.cpp | f16 | 4096 | 8 |  | 0.7843 |  | 2269 | 2.188e+04 |  |  |
| rtn_snapkv | llama.cpp | f16 | 4096 | 32 |  | 3.137 |  | 3535 | 2.267e+04 |  |  |
| rtn_snapkv | vLLM | fp8 |  |  |  |  |  |  |  |  | vllm_worker failed (-6): frame #0: c10::Error::Error(c10::SourceLocation, std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> >) + 0x9d (0x7efe55f63bfd in /content/vllm-venv/lib/python3.12/site-packages/torch/lib/libc10.so) |
| rtn_snapkv | llama.cpp | q4_0 | 512 | 1 |  | 0.004865 |  | 428.1 | 6056 |  |  |
| rtn_snapkv | llama.cpp | q4_0 | 512 | 8 |  | 0.03892 |  | 2274 | 1.796e+04 |  |  |
| rtn_snapkv | llama.cpp | q4_0 | 512 | 32 |  | 0.1557 |  | 3667 | 2.148e+04 |  |  |
| rtn_snapkv | llama.cpp | q4_0 | 2048 | 1 |  | 0.0146 |  | 410.4 | 1.29e+04 |  |  |
| rtn_snapkv | llama.cpp | q4_0 | 2048 | 8 |  | 0.1168 |  | 1818 | 2.073e+04 |  |  |
| rtn_snapkv | llama.cpp | q4_0 | 2048 | 32 |  | 0.4671 |  | 2677 | 2.223e+04 |  |  |
| rtn_snapkv | llama.cpp | q4_0 | 4096 | 1 |  | 0.02758 |  | 389.1 | 1.643e+04 |  |  |
| rtn_snapkv | llama.cpp | q4_0 | 4096 | 8 |  | 0.2206 |  | 1486 | 2.085e+04 |  |  |
| rtn_snapkv | llama.cpp | q4_0 | 4096 | 32 |  | 0.8824 |  | 1973 | 2.16e+04 |  |  |
| omniquant_infinigen | vLLM | auto |  |  |  |  |  |  |  |  | vllm_worker failed (-6): frame #0: c10::Error::Error(c10::SourceLocation, std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> >) + 0x9d (0x7fac19963bfd in /content/vllm-venv/lib/python3.12/site-packages/torch/lib/libc10.so) |
| omniquant_infinigen | llama.cpp | f16 | 512 | 1 |  | 0.0173 |  | 475 | 6203 |  |  |
| omniquant_infinigen | llama.cpp | f16 | 512 | 8 |  | 0.1384 |  | 2766 | 1.863e+04 |  |  |
| omniquant_infinigen | llama.cpp | f16 | 512 | 32 |  | 0.5536 |  | 4764 | 2.248e+04 |  |  |
| omniquant_infinigen | llama.cpp | f16 | 2048 | 1 |  | 0.0519 |  | 462.2 | 1.366e+04 |  |  |
| omniquant_infinigen | llama.cpp | f16 | 2048 | 8 |  | 0.4152 |  | 2531 | 2.175e+04 |  |  |
| omniquant_infinigen | llama.cpp | f16 | 2048 | 32 |  | 1.661 |  | 4157 | 2.319e+04 |  |  |
| omniquant_infinigen | llama.cpp | f16 | 4096 | 1 |  | 0.09804 |  | 443.4 | 1.692e+04 |  |  |
| omniquant_infinigen | llama.cpp | f16 | 4096 | 8 |  | 0.7843 |  | 2289 | 2.186e+04 |  |  |
| omniquant_infinigen | llama.cpp | f16 | 4096 | 32 |  | 3.137 |  | 3537 | 2.258e+04 |  |  |
| omniquant_infinigen | vLLM | fp8 |  |  |  |  |  |  |  |  | vllm_worker failed (-6): frame #0: c10::Error::Error(c10::SourceLocation, std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> >) + 0x9d (0x78dfc7b63bfd in /content/vllm-venv/lib/python3.12/site-packages/torch/lib/libc10.so) |
| omniquant_infinigen | llama.cpp | q4_0 | 512 | 1 |  | 0.004865 |  | 431.9 | 5931 |  |  |
| omniquant_infinigen | llama.cpp | q4_0 | 512 | 8 |  | 0.03892 |  | 2288 | 1.778e+04 |  |  |
| omniquant_infinigen | llama.cpp | q4_0 | 512 | 32 |  | 0.1557 |  | 3724 | 2.174e+04 |  |  |
| omniquant_infinigen | llama.cpp | q4_0 | 2048 | 1 |  | 0.0146 |  | 419.1 | 1.333e+04 |  |  |
| omniquant_infinigen | llama.cpp | q4_0 | 2048 | 8 |  | 0.1168 |  | 1849 | 2.081e+04 |  |  |
| omniquant_infinigen | llama.cpp | q4_0 | 2048 | 32 |  | 0.4671 |  | 2688 | 2.21e+04 |  |  |
| omniquant_infinigen | llama.cpp | q4_0 | 4096 | 1 |  | 0.02758 |  | 392.8 | 1.633e+04 |  |  |
| omniquant_infinigen | llama.cpp | q4_0 | 4096 | 8 |  | 0.2206 |  | 1487 | 2.095e+04 |  |  |
| omniquant_infinigen | llama.cpp | q4_0 | 4096 | 32 |  | 0.8824 |  | 1972 | 2.17e+04 |  |  |
