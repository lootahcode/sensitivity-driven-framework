# Quality of the exported files against the Hugging Face model

Commit 9c608a80f2f6dade1b9423d1792744ed45ff7bf4; model TinyLlama/TinyLlama-1.1B-Chat-v1.0; seed 0; written 2026-11-30 00:26:49 UTC.

Rows: the stage-ablation rows without a KV step (Baseline, E1 quantization, E2 pruning, E4 both; pruning share 0.082), so Hugging Face, vLLM and llama.cpp run the same model. Hugging Face: the model in memory (simulated rounding). vLLM: the saved GPTQ (or FP16) file; its task accuracy is scored by vLLM on the same lm-eval questions and token ids as Hugging Face (full task sets). llama.cpp: the saved GGUF; its perplexity tool scores only the second half of each window, so its perplexity is compared between rows only. Columns without a prefix are Hugging Face.

| model | row | ppl_val | vllm_ppl_val | llamacpp_ppl_val | downstream_acc_mean | vllm_downstream_acc_mean | acc_arc_easy | vllm_acc_arc_easy | acc_piqa | vllm_acc_piqa | acc_hellaswag | vllm_acc_hellaswag | acc_winogrande | vllm_acc_winogrande | vllm_size_gb | llamacpp_size_gb | error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rtn_snapkv | Baseline | 10.18 | 10.18 | 8.121 | 0.6251 | 0.625 | 0.5476 | 0.5476 | 0.7454 | 0.7454 | 0.6044 | 0.6043 | 0.603 | 0.603 | 2.2 | 2.201 |  |
| rtn_snapkv | E1 | 10.44 | 11.1 | 8.401 | 0.6235 | 0.6204 | 0.548 | 0.5362 | 0.7388 | 0.7394 | 0.598 | 0.596 | 0.6093 | 0.6101 | 0.8981 | 0.9183 |  |
| rtn_snapkv | E2 | 10.18 | 10.18 | 8.129 | 0.6261 | 0.6257 | 0.5484 | 0.548 | 0.7459 | 0.7459 | 0.6056 | 0.6058 | 0.6046 | 0.603 | 2.2 | 2.201 |  |
| rtn_snapkv | E4 | 10.44 | 11.1 | 8.401 | 0.6235 | 0.6204 | 0.548 | 0.5362 | 0.7388 | 0.7394 | 0.598 | 0.596 | 0.6093 | 0.6101 | 0.8981 | 0.9183 |  |
| omniquant_infinigen | E1 | 11.25 | 12.96 | 9.206 | 0.6126 | 0.6031 | 0.5295 | 0.5278 | 0.7416 | 0.7291 | 0.586 | 0.5737 | 0.5935 | 0.5817 | 0.8375 | 0.8963 |  |
| omniquant_infinigen | E2 | 10.18 | 10.18 | 8.129 | 0.6259 | 0.6255 | 0.5476 | 0.548 | 0.7454 | 0.7454 | 0.606 | 0.6057 | 0.6046 | 0.603 | 2.2 | 2.201 |  |
| omniquant_infinigen | E4 | 11.25 | 12.96 | 9.206 | 0.6126 | 0.6031 | 0.5295 | 0.5278 | 0.7416 | 0.7291 | 0.586 | 0.5737 | 0.5935 | 0.5817 | 0.8375 | 0.8963 |  |
