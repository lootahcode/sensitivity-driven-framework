"""Advisor feedback of 29 Nov 2026 applied to paper-wiley/paper.tex (text and tables, no new experiments).

    python apply_paper_changes_feedback_20261129.py <paper.tex> <output.tex>

Each old text must occur exactly once, otherwise nothing is written.
"""
import sys
from pathlib import Path

CHANGES = [
    # ---------------- abstract ----------------
    ("abstract: pipeline",
     r"Published quantization, pruning and KV-cache methods then follow the plan, one after another on the same model. The models are measured in Hugging Face Transformers and in vLLM, and a Bayesian search chooses the methods and the plan settings under limits on perplexity and on the time per token.",
     r"Published quantization, pruning and KV-cache methods then follow the plan, one after another on the same model. All three steps are evaluated together in a Hugging Face Transformers simulation. The quantized and pruned weights are then exported and measured in vLLM; the KV-cache step does not run in vLLM and is evaluated only in the simulation. A Bayesian search chooses the methods and the plan settings under limits on perplexity and on the time per token."),
    ("abstract: main result",
     r"The main result is a model with round-to-nearest weight-only quantization, no pruning and SnapKV that is 59 percent smaller and 21 percent faster than the uncompressed model in vLLM (0.898~GB at 2.00~ms per token against 2.200~GB at 2.54~ms) and is within both limits there (perplexity 11.10 against 10.18). The KV-cache techniques of the pipeline run only in the Hugging Face simulation, so these vLLM numbers are of the quantized and pruned model; with the 8-bit cache that vLLM itself provides, the same model holds twice as many cached tokens at a perplexity of 11.14 and 2.50~ms per token.",
     r"The main result is a model with round-to-nearest weight-only quantization (8 bits in five layers, 4 bits in the rest), no pruning and SnapKV. Its exported checkpoint is 59 percent smaller and decodes 21 percent faster than the uncompressed model in vLLM at a batch size of one (0.898~GB at 2.00~ms per token against 2.200~GB at 2.54~ms), and it is within both limits there (perplexity 11.10 against 10.18). Both gains come from the weight quantization alone: SnapKV is not part of the exported model. In a separate test of the cache that vLLM itself provides, the same model with an 8-bit cache holds twice as many cached tokens at a perplexity of 11.14 and 2.50~ms per token."),

    # ---------------- introduction ----------------
    ("intro: three gaps",
     r"Two problems remain. First, these methods are usually applied with the same setting in every layer, although the layers of an LLM differ in how sensitive they are to compression \cite{yuan2025asvd}. Second, they are judged mainly by the perplexity of a simulated model, a metric that has been described as fairly simple and widely questioned \cite{jaiswal2024compressing}, and the same compressed model is seldom tested in the inference engines that would run it.",
     r"Three gaps remain. The first is uniform against layer-sensitive compression: these methods are usually applied with the same setting in every layer, although the layers of an LLM differ in how sensitive they are to compression \cite{yuan2025asvd}. The second is simulation against the serving engine: results are mostly reported for a simulated model, and the same compressed model is seldom tested in the inference engine that would run it, where the stored weights and the kernels can differ from the simulation. The third is the reliance on perplexity alone: compressed models are judged mainly by perplexity, a metric that has been described as fairly simple and widely questioned \cite{jaiswal2024compressing}, and a small rise in perplexity need not mean a small loss of task accuracy."),
    ("intro: contributions",
     r"""  \item An evaluation in the serving engine: each final model is exported to vLLM, its real file size, memory and latency are measured, and the cases where simulated results change in the engine are reported.
  \item A multi-objective Bayesian search with limits over the joint pipeline of quantization, pruning and KV-cache compression, which produced a model that is 59 percent smaller and 21 percent faster than the uncompressed model and within both limits in vLLM. The pipeline is joint in the Hugging Face simulation; the measurements in vLLM cover quantization and pruning, because the KV-cache techniques are not built into the engine.
\end{itemize}""",
     r"""  \item A joint pipeline in simulation, which addresses the first gap: quantization, pruning and KV-cache compression are applied one after another on the same model in Hugging Face Transformers, where the perplexity and the task accuracy of the whole pipeline are measured, and a multi-objective Bayesian search with limits chooses the techniques and the plan settings.
  \item An evaluation in the serving engine, which addresses the second gap: the quantized and pruned weights of each final model are exported to vLLM, and the real file size, memory, latency and perplexity of the exported model are measured. The KV-cache techniques of the pipeline are not part of the export; the compressed caches that vLLM and llama.cpp provide themselves are measured in a separate test. The cases where a simulated result changes in the engine are reported.
  \item A stage ablation with task accuracy, which addresses the third gap: it separates the effect of each step and shows that weight-only quantization gives the gains measured in vLLM (a checkpoint that is 59 percent smaller and 21 percent faster than the uncompressed model, within both limits), while the loss of task accuracy comes from the KV-cache step in the simulation.
\end{itemize}"""),

    # ---------------- related work ----------------
    ("related: hardware paragraph and gaps",
     r"The studies above leave three gaps. There is no clear rule for choosing between quantization only, pruning only and a combination. The reported gains depend on particular kernels or hardware, and the same model is seldom measured in the engine that serves it. And the compression settings are rarely chosen for each layer from a stated requirement on latency, memory or quality. The framework of the next section addresses these three gaps on one model.",
     r"""\textbf{Hardware and kernel support.} Whether a compression method saves memory and time in practice depends on the hardware and on the kernels of the engine. Existing sparsification techniques need additional data structures and give a limited speedup on current hardware, whereas a method that leaves smaller dense matrices runs faster without further code optimization \cite{ashkboos2024slicegpt}. DayPQ reaches its speedup on a custom accelerator \cite{xu2026daypq}. The same holds for a serving engine: a model becomes smaller on disk only if the file format stores the low-bit or sparse weights as such, and it becomes faster only if the engine has a kernel for them.

The studies above leave three gaps. The compression settings are usually the same in every layer and are rarely chosen for each layer from a stated requirement on latency, memory or quality. The reported gains depend on particular kernels or hardware, and the same model is seldom measured in the engine that serves it. And the quality of a compressed model is judged mainly by perplexity. The framework of the next section addresses these three gaps on one model."""),

    # ---------------- framework: data flow ----------------
    ("framework: data flow",
     r"The quantization and pruning of Stages~1 and 2 are simulated in Hugging Face Transformers: the rounded values are written back into 16-bit tensors, and the model is then exported to the inference engine. The KV-cache techniques act inside the attention computation of the Hugging Face model. They are not part of the exported model and do not run in vLLM. Their results are therefore simulation results: they enter the Hugging Face perplexity and accuracy of a model, and no size, memory or latency measured in vLLM includes them.",
     r"""Each configuration is measured along two paths, summarized in Table~\ref{tab:flow}. On the simulation path, quantization (Q), pruning (P) and KV-cache compression (KV) all act on one model in Hugging Face Transformers: the rounded values of Stages~1 and 2 are written back into 16-bit tensors, and the KV-cache techniques act inside the attention computation of that model. This path gives the Hugging Face perplexity and the task accuracy of the whole pipeline. On the engine path, the weights of the model after Q and P are written into a checkpoint for the inference engine. A checkpoint holds weights, and the KV-cache techniques change how attention is computed while the model runs and not the weights, so they cannot be stored in it; vLLM uses its own attention code. This path gives the file size, the peak memory, the decode latency and the vLLM perplexity, and none of these includes the KV-cache step. The results of the KV-cache techniques are therefore simulation results. A compressed cache in an engine is the engine's own method (an 8-bit cache in vLLM, a 4-bit cache in llama.cpp) and is measured in a separate test (Section~\ref{sec:ablation}).

\begin{table}[tp]
\caption{Where each step of the pipeline is evaluated. Q: quantization; P: pruning; KV: the KV-cache techniques of Stage~3.}
\label{tab:flow}
\small
\renewcommand{\arraystretch}{1.15}
\begin{tabularx}{\textwidth}{>{\raggedright\arraybackslash}p{3.2cm}>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X}
\hline
 & \textbf{Hugging Face simulation} & \textbf{Exported checkpoint in vLLM} \\
\hline
Q (Stage~1) & Rounded values in 16-bit tensors & Stored as integers, rounded again onto the grids of the format \\
P (Stage~2) & Pruned weights set to zero & Zeros stored like any other weight \\
KV (Stage~3) & Inside the attention computation & Not included \\
Engine's own cache & Not used & 8-bit cache, separate test \\
Measured & Perplexity, task accuracy & File size, peak memory, decode latency, perplexity \\
\hline
\end{tabularx}
\end{table}

"""),
    # ---------------- table 1 ----------------
    ("table 1",
     r"""1: quantization & Weights: round-to-nearest, GPTQ \cite{frantar2023gptq}, AWQ \cite{lin2024awq}, OmniQuant \cite{shao2024omniquant}, SqueezeLLM \cite{kim2024squeezellm}, SpQR \cite{dettmers2024spqr}, EfficientQAT \cite{chen2025efficientqat}, QuIP \cite{chee2023quip}, QuIP\# \cite{tseng2024quipsharp}, PB-LLM \cite{shang2023pbllm}, bitsandbytes storage. Activations: round-to-nearest, SmoothQuant \cite{xiao2023smoothquant} \\
2: pruning & Unstructured (Wanda criterion \cite{sun2024wanda}); structured removal of feed-forward channels; low-rank factorization (activation-aware SVD \cite{yuan2025asvd}) \\""",
     r"""1: quantization & Weights: round-to-nearest, GPTQ \cite{frantar2023gptq}, AWQ \cite{lin2024awq}, OmniQuant \cite{shao2024omniquant}, SqueezeLLM \cite{kim2024squeezellm}, SpQR \cite{dettmers2024spqr}, EfficientQAT \cite{chen2025efficientqat}, QuIP \cite{chee2023quip}, QuIP\# \cite{tseng2024quipsharp}, PB-LLM \cite{shang2023pbllm}, bitsandbytes storage (the NF4 format for 4-bit layers and the 8-bit integer format for 8-bit layers). Activations: round-to-nearest, SmoothQuant \cite{xiao2023smoothquant} \\
2: pruning, in the search & Unstructured (Wanda criterion \cite{sun2024wanda}); structured removal of feed-forward channels \\
2: pruning, single-technique test only & Low-rank factorization (activation-aware SVD \cite{yuan2025asvd}) \\"""),

    # ---------------- eq. score: normalisation ----------------
    ("score normalisation",
     r"and the scores are converted to ranks $s_l \in [0, 1]$, with $s_l = 1$ for the most sensitive layer. Second,",
     r"""and the scores are converted to ranks in $[0, 1]$. The $n$ layers are sorted by $r_l$ in increasing order, layer $l$ receives its position $k_l \in \{0, \ldots, n-1\}$ in this order, and
\begin{equation}
  s_l = \frac{k_l}{n - 1},
  \label{eq:rank}
\end{equation}
so that $s_l = 0$ for the least sensitive layer and $s_l = 1$ for the most sensitive one ($n = 22$ here). Layers with the same $r_l$ share the mean of their positions. If all $r_l$ are equal, every $s_l$ is set to 0, and a perplexity that is not finite after a layer is skipped is replaced by the largest representable number, so that the layer is still ranked last. Ranks are used instead of the raw values because one very large $r_l$ would otherwise push all other layers to one end of the scale. Second,"""),
    ("perplexity as limit: where measured",
     r"Third, it is a limit of the search: a configuration is accepted only if its validation perplexity is at most a stated value.",
     r"Third, it is a limit of the search: a configuration is accepted only if its validation perplexity is at most a stated value. Unless stated otherwise, this is the perplexity of the simulated model in Hugging Face, before export."),

    # ---------------- joint optimisation: P(x) and failures ----------------
    ("P(x) definition",
     r"and let $P(x)$ be the validation perplexity, $L(x)$ the vLLM decode latency in ms per token and $S(x)$ the model size in GB of the model built from $x$.",
     r"and let $P(x)$ be the validation perplexity, $L(x)$ the decode latency in ms per token and $S(x)$ the model size in GB of the model built from $x$. $L(x)$ is always measured after export, on the checkpoint loaded in vLLM. $P(x)$ is measured before export, on the simulated model in Hugging Face with all three steps applied, in the four searches that give the final models; in two further searches it is measured after export, on the checkpoint in vLLM (Section~\ref{sec:ablation})."),
    ("constraint handling",
     r"which is zero for a configuration that meets both limits. Among the configurations with $c(x) = 0$, the final model is the one with the smallest $f_1$; ties are broken by $f_2$ and then by $f_3$.",
     r"which is zero for a configuration that meets both limits. A configuration with $c(x) > 0$ is not discarded: its objective values and $c(x)$ are returned to the optimizer, which learns from them where the limits lie, but it cannot become the final model. A configuration that cannot be built or measured is recorded as a failed try with a positive constraint value. Among the configurations with $c(x) = 0$, the final model is the one with the smallest $f_1$; ties are broken by $f_2$ and then by $f_3$. If no configuration has $c(x) = 0$, the search gives no final model. When $P(x)$ is measured before export, a configuration can meet the limit in simulation and exceed it after export. Such a case is found when the final model is evaluated in full, where its perplexity is also measured in vLLM, and it is reported with both values (Table~\ref{tab:finals})."),

    # ---------------- implementation: export formats ----------------
    ("export formats",
     r"vLLM runs in its own Python environment and is started as a worker process; weight-only models are exported as a GPTQ-format checkpoint with per-layer bit widths, and models with rounded activations as a compressed-tensors checkpoint.",
     r"vLLM runs in its own Python environment and is started as a worker process. Weight-only models are exported as a GPTQ-format checkpoint: every linear layer of the decoder is stored as integers of 2, 3, 4 or 8 bits, each decoder layer at the width of its plan, with one scale and one zero point for each group of weights; the group size is that of the configuration (32, 64 or 128 weights, or one group per output channel). The embeddings, the normalization layers and the output layer stay in FP16. vLLM loads only symmetric grids in this format, so the export rounds the weights again onto a symmetric grid for each group, whose scale is set by the largest weight of the group. The grid that a technique used while it rounded, such as a learned clipping range, is not kept, so the stored weights can differ from the simulated ones. Models with rounded activations are exported as a compressed-tensors checkpoint, in which the weights are stored in the same way and each decoder layer also has its number of activation bits; vLLM rounds the activations while the model runs. The Stage~3 KV-cache techniques are not in either checkpoint, because they are changes to the attention computation of the Hugging Face model and not weights."),

    # ---------------- experimental configuration: sessions ----------------
    ("sessions",
     r"The three experiments of Section~\ref{sec:ablation} (score validation, equal-size plans and stage ablation) ran in separate sessions, so their latencies are compared only with each other.",
     r"The three experiments of Section~\ref{sec:ablation} (score validation, equal-size plans and stage ablation) ran in separate sessions on another A100 machine, so their latencies are compared only with each other. This is why the FP16 model decodes in 2.54~ms per token in the session of the final models (Table~\ref{tab:finals}) and in 2.80 to 2.81~ms in the session of the stage ablation (Table~\ref{tab:ablation}), and the round-to-nearest model in 2.00 and 1.98~ms."),

    # ---------------- 5.1 ----------------
    ("5.1 search names",
     r"Under the two limits, the search for the lowest perplexity chose OmniQuant on the weights only (threshold 0.857, per-channel groups, 32 calibration windows of C4), unstructured pruning with a ratio of 0.082 and InfiniGen. When only weight-only quantization was allowed, the search chose round-to-nearest (threshold 0.800, which protects five layers; groups of 64; 128 windows of C4), no pruning and SnapKV. The two searches for the smallest model chose GPTQ with round-to-nearest activations, no pruning and InfiniGen, and SqueezeLLM with SmoothQuant, unstructured pruning with a ratio of 0.262 and InfiniGen.",
     r"Under the two limits, the search for the lowest perplexity (search~i) chose OmniQuant on the weights only (threshold 0.857, per-channel groups, 32 calibration windows of C4), unstructured pruning with a ratio of 0.082 and InfiniGen. When only weight-only quantization was allowed (search~ii), the search chose round-to-nearest (threshold 0.800, which protects five layers; groups of 64; 128 windows of C4), no pruning and SnapKV. The two searches for the smallest model (searches~iii and iv) chose GPTQ with round-to-nearest activations, no pruning and InfiniGen, and SqueezeLLM with SmoothQuant, unstructured pruning with a ratio of 0.262 and InfiniGen."),
    ("table 2 caption",
     r"\caption{Final models of four searches over the joint pipeline, measured in vLLM with the same settings for every column.",
     r"\caption{Final models of the four searches (i) to (iv) of Section~\ref{sec:method} over the joint pipeline, measured in vLLM in one session with the same settings for every column. (i): lowest perplexity under both limits; (ii): the same with weight-only quantization; (iii): smallest size under the perplexity limit; (iv): the same with narrower ranges. The Hugging Face perplexity is of the simulated model with all three steps; the vLLM perplexity is of the exported checkpoint, without the KV-cache step."),
    ("table 2 header",
     r" & \textbf{FP16} & \textbf{Lowest perplexity, two limits} & \textbf{Weight-only, two limits} & \textbf{Smallest size, perplexity limit} & \textbf{Smallest size, narrower ranges} \\",
     r" & \textbf{FP16} & \textbf{Search (i)} & \textbf{Search (ii)} & \textbf{Search (iii)} & \textbf{Search (iv)} \\"),
    ("table 2 ppl rows",
     r"""HF perplexity & 10.18 / 10.62 & 11.50 / 11.91 & 11.12 / 11.52 & 11.23 / 11.62 & 11.44 / 11.87 \\
vLLM perplexity & 10.18 / 10.62 & 13.00 / 13.41 & 11.10 / 11.54 & 12.09 / 12.52 & 11.46 / 11.89 \\""",
     r"""HF perplexity, validation & 10.18 & 11.50 & 11.12 & 11.23 & 11.44 \\
HF perplexity, held-out & 10.62 & 11.91 & 11.52 & 11.62 & 11.87 \\
vLLM perplexity, validation & 10.18 & 13.00 & 11.10 & 12.09 & 11.46 \\
vLLM perplexity, held-out & 10.62 & 13.41 & 11.54 & 12.52 & 11.89 \\"""),
    ("table 2 caption tail",
     r"The KV-cache technique of a column acts only on the Hugging Face perplexity and accuracy. Perplexity is given on the validation set and on the held-out set. Lower is better",
     r"The KV-cache technique of a column acts only on the Hugging Face perplexity and accuracy. Lower is better"),

    # ---------------- 5.2 ----------------
    ("5.2 why slow and why OmniQuant differs",
     r"The two models found with the perplexity limit only also round the activations and are 13.5 and 16.7 times slower than FP16 in vLLM, which runs such models on slower kernels; the latency limit moved the search to weight-only quantization. The round-to-nearest model is the only one of the four that is within both limits when the perplexity is also measured in vLLM (11.10).",
     r"The two models found with the perplexity limit only also round the activations and are 13.5 and 16.7 times slower than FP16 in vLLM (34.42 and 42.45~ms per token). The reason is the execution path and not the size of the model: vLLM runs weight-only checkpoints with its compiled kernels, while a checkpoint with rounded activations runs on a separate set of kernels in eager mode, without compilation and without CUDA graphs, because compiling a model with rounded activations failed in the vLLM version used (0.31.0). The latencies of the two kinds of model are therefore not measured on the same execution path. The latency limit moved the search to weight-only quantization. The round-to-nearest model is the only one of the four that is within both limits when the perplexity is also measured in vLLM (11.10). The OmniQuant model of search~(i) meets the perplexity limit in Hugging Face (11.50) and exceeds it in vLLM (13.00). The difference comes from the export and not from the KV-cache step: for the same quantized weights without that step, the perplexity is 11.25 in Hugging Face and 12.96 in vLLM (Section~\ref{sec:resource}). The export rounds the weights a second time onto a symmetric grid set by the largest weight of each group, and the clipping ranges that OmniQuant learned are not kept in this step; for round-to-nearest the same step raises the perplexity less, from 10.44 to 11.10."),

    # ---------------- table 3 ----------------
    ("table 3 caption",
     r"The perplexity of this work is the Hugging Face value on the validation set. Lower is better",
     r"The perplexity of this work is the Hugging Face value on the validation set, for TinyLlama-1.1B-Chat-v1.0 and windows of 512 tokens. QK-Wanda evaluates windows of 2{,}048 tokens, and Thanos reports the WikiText-2 perplexity of its own uncompressed TinyLlama; the uncompressed values (10.18, 7.77 and 7.97) are therefore not comparable, and only the change against each study's own uncompressed model is compared. Lower is better"),

    # ---------------- 5.3 ----------------
    ("5.3 latency and memory",
     r"\textbf{Latency and memory.} In vLLM, the two weight-only models need 1.98 and 2.00~ms per token against 2.54~ms for FP16, and the two models with rounded activations need 34.42 and 42.45~ms. The peak GPU memory of the four models is 2.40 to 2.46~GB against 3.77~GB, which is about 35 percent lower (Table~\ref{tab:finals}).",
     r"\textbf{Latency and memory.} In vLLM, the two weight-only models need 1.98~ms (OmniQuant, search~i) and 2.00~ms (round-to-nearest, search~ii) per token against 2.54~ms for FP16, and the two models with rounded activations need 34.42 and 42.45~ms. The peak GPU memory of the four models is 2.40 to 2.46~GB against 3.77~GB, which is about 35 percent lower (Table~\ref{tab:finals})."),
    ("5.3 simulation against engine",
     r"For the quantized model alone (row E1 of Table~\ref{tab:ablation}) the perplexity is 10.44 in Hugging Face and 11.10 in vLLM for round-to-nearest, and 11.25 and 12.96 for OmniQuant: the export raises it in both cases.",
     r"For the quantized model alone (the two rows E1 of Table~\ref{tab:ablation}, columns HF perplexity and vLLM perplexity) the perplexity is 10.44 in Hugging Face and 11.10 in vLLM for round-to-nearest, and 11.25 and 12.96 for OmniQuant: the export raises it in both cases."),

    # ---------------- table 4 / 5 / 6 / 7 captions ----------------
    ("table 4 caption",
     r"Sizes are the predicted weight memory for round-to-nearest, GPTQ and OmniQuant; for SqueezeLLM they are 0.79, 0.84, 0.94 and 1.12~GB.}",
     r"The sizes in the header are the predicted Hugging Face weight memory in GB, computed from the bits of the plan and not measured on a file, for round-to-nearest, GPTQ and OmniQuant; for SqueezeLLM they are 0.79, 0.84, 0.94 and 1.12~GB. Round-to-nearest, GPTQ and OmniQuant use groups of 128 weights.}"),
    ("table 4 header",
     r"\textbf{Technique} & (0.78~GB) & (0.79~GB) & Plan & Inverse & Random & Plan & Inverse & Random \\",
     r"\textbf{Technique} (perplexity) & (0.78~GB) & (0.79~GB) & Plan & Inverse & Random & Plan & Inverse & Random \\"),
    ("table 5 caption",
     r"\caption{Weight-only quantization in Hugging Face at equal perplexity: predicted weight memory in GB of the smallest plan of each kind that reaches the target validation perplexity (smaller is better). The targets are the perplexities of the score plans with 8 bits in 5 and in 11 layers. Inverse and random plans were built with 5 and with 11 layers at 8 bits; none: no such plan reaches the target.}",
     r"\caption{Weight-only quantization in Hugging Face at equal perplexity: predicted Hugging Face weight memory in GB of the smallest plan of each kind that reaches the target validation perplexity (smaller is better). The targets are the perplexities of the score plans with 8 bits in 5 and in 11 layers. The candidates are the plans of Table~\ref{tab:equal}: inverse and random plans with 5 and with 11 layers at 8 bits and 4 bits in the rest, so every size in this table is one of the sizes of Table~\ref{tab:equal}; none: no such plan reaches the target.}"),
    ("table 5 header",
     r"\textbf{Technique} & Perplexity & Plan & Inverse & Random & Perplexity & Plan & Inverse & Random \\",
     r"\textbf{Technique} & Perplexity & Plan (GB) & Inverse (GB) & Random (GB) & Perplexity & Plan (GB) & Inverse (GB) & Random (GB) \\"),
    ("table 6 caption",
     r"Weights only; no pruning and no KV-cache step. This is a separate run from Table~\ref{tab:equal}, so the values of a technique can differ slightly between the two tables.}",
     r"Weights only; no pruning and no KV-cache step. The size is the predicted Hugging Face weight memory, as in Table~\ref{tab:equal}. This is a separate run from Table~\ref{tab:equal}, made on another GPU (RTX~5070~Ti against A100), so the perplexity of a technique can differ in the second decimal between the two tables (GPTQ 10.68 against 10.63 and OmniQuant 10.90 against 10.89 with 4 bits in every layer); the sizes agree (0.777 and 1.019~GB against 0.78 and 1.02~GB).}"),
    ("table 7 caption",
     r"A ratio of 0.3 in every layer removes 26 percent of the weights.}",
     r"The ratio is the share removed from the weights of a decoder layer. The decoder layers hold 88 percent of the weights of the model, and the embeddings and the output layer are not pruned, so ratios of 0.3, 0.4 and 0.5 in every layer remove 26, 35 and 44 percent of all weights of the model, and the plan version half of that.}"),

    # ---------------- 5.4 ablation text ----------------
    ("ablation: pruning ratio of which model",
     r"Pruning alone at this ratio, which removes 5.6 percent of the weights, leaves perplexity, file size and latency unchanged,",
     r"The pruning rows of both blocks use a ratio of 0.082, the value that the search chose for the OmniQuant model; the round-to-nearest final model itself has a ratio of 0. Pruning alone at this ratio (rows E2), which removes 5.6 percent of the weights, leaves perplexity, file size and latency unchanged,"),
    ("ablation: session note",
     r"for round-to-nearest the vLLM file falls from 2.200 to 0.898~GB, the peak memory from 3.77 to 2.45~GB and the decode latency from 2.80 to 1.98~ms per token, for a Hugging Face perplexity of 10.44",
     r"for round-to-nearest the vLLM file falls from 2.200 to 0.898~GB, the peak memory from 3.77 to 2.45~GB and the decode latency from 2.80 to 1.98~ms per token (in the session of this table; 2.54 to 2.00~ms in the session of Table~\ref{tab:finals}), for a Hugging Face perplexity of 10.44"),
    ("table 8 caption",
     r"Perplexity on the validation set; accuracy measured in Hugging Face. vLLM was measured on the model before the KV-cache step, so rows that differ only in KV share their vLLM values. Lower is better except for accuracy.}",
     r"Perplexity on the validation set; accuracy measured in Hugging Face. vLLM was measured on the model before the KV-cache step, so rows that differ only in KV share their vLLM values. The pruning ratio of the rows with P is 0.082 in both blocks. This table was measured in a separate session from Table~\ref{tab:finals}, so its latencies (FP16: 2.80 and 2.81~ms per token) are compared only within the table. Lower is better except for accuracy.}"),
    ("table 8 columns",
     r"\begin{tabularx}{\textwidth}{>{\raggedright\arraybackslash}p{1.0cm}>{\raggedright\arraybackslash}p{1.5cm}>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X}",
     r"\begin{tabularx}{\textwidth}{>{\raggedright\arraybackslash}p{1.0cm}>{\raggedright\arraybackslash}p{1.4cm}>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X}"),
    ("table 8 header",
     r"\textbf{Row} & \textbf{Stages} & HF perplexity & ARC-Easy & PIQA & Hella\-Swag & Wino\-Grande & Mean accuracy & vLLM file (GB) & Peak memory (GB) & Decode (ms/token) \\",
     r"\textbf{Row} & \textbf{Stages} & HF perplexity & vLLM perplexity & ARC-Easy & PIQA & Hella\-Swag & Wino\-Grande & Mean accuracy & vLLM file (GB) & Peak memory (GB) & Decode (ms/token) \\"),
    ("table 8 block 1 title",
     r"\multicolumn{11}{l}{\textbf{Round-to-nearest ($\tau$ 0.800), SnapKV}} \\",
     r"\multicolumn{12}{l}{\textbf{Round-to-nearest ($\tau$ 0.800), SnapKV}} \\"),
    ("table 8 block 2 title",
     r"\multicolumn{11}{l}{\textbf{OmniQuant ($\tau$ 0.857), InfiniGen}} \\",
     r"\multicolumn{12}{l}{\textbf{OmniQuant ($\tau$ 0.857), InfiniGen}} \\"),
    ("t8 r1", r"Baseline & none & 10.18 & 0.548 & 0.745 & 0.604 & 0.603 & 0.625 & 2.200 & 3.77 & 2.80 \\", r"Baseline & none & 10.18 & 10.18 & 0.548 & 0.745 & 0.604 & 0.603 & 0.625 & 2.200 & 3.77 & 2.80 \\"),
    ("t8 r2", r"E1 & Q & 10.44 & 0.548 & 0.739", r"E1 & Q & 10.44 & 11.10 & 0.548 & 0.739"),
    ("t8 r3", r"E2 & P & 10.18 & 0.548 & 0.746", r"E2 & P & 10.18 & 10.18 & 0.548 & 0.746"),
    ("t8 r4", r"E3 & KV & 10.82 & 0.332", r"E3 & KV & 10.82 & 10.18 & 0.332"),
    ("t8 r5", r"E4 & Q + P & 10.44 & 0.548", r"E4 & Q + P & 10.44 & 11.10 & 0.548"),
    ("t8 r6", r"E5 & Q + KV & 11.11 & 0.325", r"E5 & Q + KV & 11.11 & 11.10 & 0.325"),
    ("t8 r7", r"E6 & Q + P + KV & 11.11 & 0.325", r"E6 & Q + P + KV & 11.11 & 11.10 & 0.325"),
    ("t8 r8", r"Baseline & none & 10.18 & 0.548 & 0.745 & 0.604 & 0.603 & 0.625 & 2.200 & 3.77 & 2.81 \\", r"Baseline & none & 10.18 & 10.18 & 0.548 & 0.745 & 0.604 & 0.603 & 0.625 & 2.200 & 3.77 & 2.81 \\"),
    ("t8 r9", r"E1 & Q & 11.25 & 0.529", r"E1 & Q & 11.25 & 12.96 & 0.529"),
    ("t8 r10", r"E2 & P & 10.18 & 0.548 & 0.745", r"E2 & P & 10.18 & 10.18 & 0.548 & 0.745"),
    ("t8 r11", r"E3 & KV & 10.36 & 0.464", r"E3 & KV & 10.36 & 10.18 & 0.464"),
    ("t8 r12", r"E4 & Q + P & 11.25 & 0.529", r"E4 & Q + P & 11.25 & 12.96 & 0.529"),
    ("t8 r13", r"E5 & Q + KV & 11.47 & 0.432", r"E5 & Q + KV & 11.47 & 12.96 & 0.432"),
    ("t8 r14", r"E6 & Q + P + KV & 11.47 & 0.432", r"E6 & Q + P + KV & 11.47 & 12.96 & 0.432"),

    # ---------------- 5.4 summary table + 5.5 ----------------
    ("summary table and discussion",
     r"""\subsection{Discussion and Limitations}

Four points stand out.""",
     r"""\textbf{Summary.} Table~\ref{tab:claims} collects the questions of this section, the result that answers each of them and what follows from it.

\begin{table}[tp]
\caption{Summary of the ablation and sensitivity analysis.}
\label{tab:claims}
\scriptsize
\renewcommand{\arraystretch}{1.2}
\begin{tabularx}{\textwidth}{>{\raggedright\arraybackslash}p{3.3cm}>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}p{4.2cm}}
\hline
\textbf{Claim or hypothesis} & \textbf{Metric or ablation result} & \textbf{Takeaway} \\
\hline
Layer sensitivity is uneven & Skipping layer 0 raises the calibration perplexity by 1{,}176 and layer 2 by 368; 17 of the 22 layers by 1.4 to 5.7 & A few layers need protection \\
The skipping score predicts the damage of compressing one layer & Spearman correlation 0.04 to 0.41 on the calibration text and 0.42 to 0.54 on the validation set & Only a weak to moderate predictor for a single layer \\
At equal size, the score chooses better layers & Lower perplexity than the inverse plan in 8 of 8 cases and than every random plan in 6 of 8 (Table~\ref{tab:equal}) & Better than inverse and random allocation \\
At equal perplexity, the score plan is smaller & As small as or smaller than inverse and random plans in every case (Table~\ref{tab:equalppl}) & Same conclusion from the other side \\
The plan beats 4 bits in every layer at equal size & Not supported: 8 bits in 5 layers with 3 bits in the rest gives 12.55 against 10.97 for round-to-nearest & The plan trades size for quality \\
Pruning helps in the engine & Ratio 0.082: no change after 4-bit rounding. Ratios 0.3 to 0.5 alone: perplexity 10.66 to 14.12, file and latency unchanged in vLLM & No gain in size or speed without sparse storage or kernels \\
Quantization gives the gains in the engine & Rows E1: file 2.200 to 0.898~GB, mean accuracy 0.624 against 0.625 & Weight-only quantization gives the size and speed gains \\
The KV-cache step costs accuracy & Rows E3: mean accuracy 0.497 (SnapKV) and 0.562 (InfiniGen) against 0.625, in simulation & The accuracy loss comes from this step, in the harsh setting used here \\
\hline
\end{tabularx}
\end{table}

\subsection{Discussion and Limitations}

Four points stand out."""),
    ("limitations in three groups",
     r"The evidence has limits. The results are for one model of 1.1 billion parameters and one run of each configuration, on one GPU and not on an edge device, so they may not carry over unchanged to other architectures, sizes or hardware. The comparison with published work is limited to Hugging Face, because no published TinyLlama result exists in vLLM, and it uses relative changes under different evaluation settings and accuracy tasks. Most techniques are simplified re-implementations, and their numbers are not those of the original methods. The KV-cache techniques of the pipeline run only in the Hugging Face model, and they could not be exported, so the pipeline is joint only in simulation and its measured gains in the engine are those of quantization; the compressed caches measured in vLLM and llama.cpp are the engines' own methods. Accuracy was measured in Hugging Face and not on the exported model. Finally, the number of tries of a search is small compared with the search space, and a search that found no acceptable configuration does not show that none exists.",
     r"""The evidence has limits of three kinds.

\textbf{Simulation and serving engine.} The KV-cache techniques of the pipeline run only in the Hugging Face model and could not be exported, so the pipeline is joint only in simulation and its measured gains in the engine are those of quantization; the compressed caches measured in vLLM and llama.cpp are the engines' own methods, tested at a batch of one and with short texts. The export rounds the weights again, and the searches that give the final models checked the perplexity limit before export. Task accuracy was measured in Hugging Face and not on the exported model. Most techniques are simplified re-implementations, and their numbers are not those of the original methods.

\textbf{Search budget, repeated runs and models.} Each search had 30 or 40 tries, which is small compared with the search space, and a search that found no acceptable configuration does not show that none exists. Each configuration was run once, so the variation between repeated runs was not measured, and the latency of the same model differed by up to about 10 percent between sessions (FP16: 2.54 and 2.80~ms per token). The results are for one model of 1.1 billion parameters, on one type of GPU and not on an edge device, so they may not carry over unchanged to other architectures, sizes or hardware.

\textbf{Perplexity and task accuracy.} The searches used perplexity and latency as limits and did not use task accuracy, which was measured only for the final models and the stage ablation; perplexity did not show the accuracy cost of the KV-cache step. That cost was measured in the harsh setting in which the eviction techniques are scored here. The comparison with published work is limited to Hugging Face, because no published TinyLlama result exists in vLLM, and it uses relative changes under different evaluation settings and accuracy tasks."""),

    # ---------------- conclusion ----------------
    ("conclusion main result",
     r"The main result is a model with round-to-nearest weight-only quantization, no pruning and SnapKV that is 59 percent smaller and 21 percent faster than the uncompressed model and within both limits in vLLM (0.898~GB, 2.00~ms per token, perplexity 11.10); SnapKV runs only in Hugging Face, so these vLLM numbers are of the model without it.",
     r"The main result is a model with round-to-nearest weight-only quantization, no pruning and SnapKV whose exported checkpoint is 59 percent smaller and 21 percent faster than the uncompressed model and within both limits in vLLM (0.898~GB, 2.00~ms per token, perplexity 11.10). These gains in size and latency come from the weight-only quantization: SnapKV runs only in Hugging Face, so the vLLM numbers are of the model without it."),
    ("conclusion plan claim",
     r"At equal size the per-layer plan was better than inverse and random plans, although the skipping score predicts the damage to a single layer only weakly, and it was not better than 4 bits in every layer at equal size.",
     r"In the comparisons at a fixed size, the per-layer plan gave a lower perplexity than inverse and random choices of layers, although the skipping score predicts the damage to a single layer only weakly. No claim is made that it is better than 4 bits in every layer at the same size: the plans of that size that were tested were worse."),
    ("future work",
     r"Future work should repeat the study on larger models, round the weights directly to the values that the target engine can store, search with an accuracy limit and without a KV-cache step, measure engines that can store sparse weights, and test compressed caches in the engines with longer contexts and larger batches.",
     r"Five further experiments follow directly from these limits. The first is to measure perplexity and task accuracy on the exported models and to check the perplexity limit of the search after export. The second is to test the compressed caches of the engines with longer contexts and larger batches, where their gain in memory and in the number of parallel requests should appear. The third is to compare the skipping score with the measured loss of rounding each layer to 4 and 3 bits and to test a score that combines the two. The fourth is to repeat the main searches several times and on a second model of another size or architecture. The fifth is to restrict unstructured pruning in the search to engines that can store or run sparse weights, and to add a task accuracy among the limits."),
]


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    t = src.read_bytes().decode("utf-8")
    for name, old, new in CHANGES:
        n = t.count(old)
        if n != 1:
            sys.exit(f"STOP: '{name}' found {n} times, nothing written")
        t = t.replace(old, new)
        print("done", name)
    dst.write_bytes(t.encode("utf-8"))


if __name__ == "__main__":
    main()
