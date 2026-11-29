"""Eleventh set of anchored changes to thesis-single-file.tex: advisor feedback of 29 Nov 2026
(text and tables only, no new experiments).

    python apply_report_changes_11.py <thesis-single-file.tex> <output.tex>

Each old text must occur exactly once, otherwise nothing is written.
"""
import sys
from pathlib import Path

GAIN_NOTE = r" Both gains come from the weight quantization and are measured on the exported checkpoint in vLLM at a batch of one."

CHANGES = [
    # ---- abstract and executive summary ----------------------------------------------------------
    ("abstract: where each step is evaluated",
     r"Stage~4 measures the model in Hugging Face Transformers, llama.cpp and vLLM;",
     r"Stage~4 measures the model in Hugging Face Transformers, where all three steps are evaluated together in simulation, and exports the quantized and pruned weights to llama.cpp and vLLM, where the KV-cache step does not run;"),
    ("abstract: gains qualified",
     r"which is 59 percent smaller and 21 percent faster, and its vLLM perplexity of 11.10 against 10.18 is within both limits.",
     r"which is 59 percent smaller and 21 percent faster, and its vLLM perplexity of 11.10 against 10.18 is within both limits." + GAIN_NOTE),
    ("exec summary: gains qualified",
     r"It is 59 percent smaller and 21 percent faster, and it is within both limits in vLLM (perplexity 11.10 against 10.18).",
     r"It is 59 percent smaller and 21 percent faster, and it is within both limits in vLLM (perplexity 11.10 against 10.18)." + GAIN_NOTE),

    # ---- chapter 4 ---------------------------------------------------------------------------------
    ("score normalisation edge cases",
     r"where $n$ is the number of layers and tied layers share the average rank. The most sensitive layer therefore has $s_l = 1$ and the most robust has $s_l = 0$.",
     r"where $n$ is the number of layers, $\mathrm{rank}(r_l)$ is the position of layer $l$ in increasing order of $r_l$, counted from 0 to $n - 1$, and tied layers share the average rank. The most sensitive layer therefore has $s_l = 1$ and the most robust has $s_l = 0$. If all $r_l$ are equal, every $s_l$ is set to 0, and a perplexity that is not finite after a layer is bypassed is replaced by the largest representable number, so that the layer is still ranked last. Ranks are used instead of the raw values because one very large $r_l$ would otherwise push all other layers to one end of the scale."),
    ("stage 1 table: bitsandbytes formats",
     r"the 4-bit and 8-bit storage of the bitsandbytes library \\",
     r"the storage formats of the bitsandbytes library (NF4 for 4-bit layers and the 8-bit integer format for 8-bit layers) \\"),
    ("export: data flow",
     r"Table~\ref{tab:ch4-engines} summarises how a model reaches each engine.",
     r"A model is measured along two paths. On the simulation path, quantization, pruning and the KV-cache technique all act on one model in Hugging Face Transformers, which gives the Hugging Face perplexity and the task accuracy of the whole pipeline. On the engine path, the weights of the model after quantization and pruning are written into a file for the engine, which gives the file size, the memory, the latency and the perplexity in the engine. A file for an engine holds weights, and the KV-cache techniques change how attention is computed while the model runs and not the weights, so they cannot be stored in it; no measurement made in an engine includes them. Table~\ref{tab:ch4-engines} summarises how a model reaches each engine."),
    ("export: grids",
     r"The weights are re-rounded onto symmetric per-group grids, because vLLM loads only symmetric grids in this format. \\",
     r"The weights are stored as integers with one scale and one zero point for each group of weights, with the group size of the run. They are re-rounded onto symmetric per-group grids, whose scale is set by the largest weight of the group, because vLLM loads only symmetric grids in this format; the grid that a technique used while it rounded, such as a learned clipping range, is not kept. \\"),
    ("export: eager mode",
     r"Second, in vLLM the weight-only models and the models with rounded activations run on different kernels: in the experiments of this thesis",
     r"Second, in vLLM the weight-only models and the models with rounded activations run on different kernels: weight-only models run with the compiled kernels of the engine, while models with rounded activations run on a separate set of kernels in eager mode, without compilation and without CUDA graphs, because compiling a model with rounded activations failed in the vLLM version used. In the experiments of this thesis"),
    ("requirement: before or after export",
     r"where the objectives $f_1, \ldots, f_k$ ($k \le 3$) are taken from $P$, $L$ and $S$ in a stated order, $P_{\max} = 11.5$ and $L_{\max} = 2.5$~ms per token.",
     r"where the objectives $f_1, \ldots, f_k$ ($k \le 3$) are taken from $P$, $L$ and $S$ in a stated order, $P_{\max} = 11.5$ and $L_{\max} = 2.5$~ms per token. $L(x)$ is always measured after export, on the model loaded in vLLM. $P(x)$ is measured before export, on the Hugging Face model with all three stages applied, except in the two searches of Chapter~5 that judge the perplexity in vLLM. When $P(x)$ is measured before export, a point can meet the limit in simulation and exceed it after export; this is found when the final model is evaluated in the engines (Section~\ref{sec:ch4-final}), and both values are then reported."),

    # ---- chapter 5 ---------------------------------------------------------------------------------
    ("5.6.1: why OmniQuant differs in vLLM",
     r"Its perplexity is 11.50 in Hugging Face but 13.00 in vLLM, and its mean accuracy is 0.556 against 0.625 for FP16, a relative drop of 11.1 percent.",
     r"Its perplexity is 11.50 in Hugging Face but 13.00 in vLLM, and its mean accuracy is 0.556 against 0.625 for FP16, a relative drop of 11.1 percent. The difference between the engines comes from the export and not from the KV-cache step: for the same quantized weights without that step the perplexity is 11.25 in Hugging Face and 12.96 in vLLM (Section~\ref{sec:ch5-checks}). The export rounds the weights a second time onto a symmetric grid set by the largest weight of each group, and the clipping ranges that OmniQuant learned are not kept in this step (Section~\ref{sec:ch4-export}); for round-to-nearest the same step raises the perplexity less, from 10.44 to 11.10."),
    ("checks: sessions",
     r"They were run on the A100; the latencies of the stage ablation come from a separate session, so they are compared only with each other.",
     r"They were run on the A100; the latencies of the stage ablation come from a separate session on another A100 machine, so they are compared only with each other. This is why the FP16 model decodes in 2.54~ms per token in Table~\ref{tab:ch5-finals} and in 2.80 to 2.81~ms in Table~\ref{tab:ch5-ablation}, and the round-to-nearest model in 2.00 and 1.98~ms."),
    ("equal-size caption",
     r"Sizes are the predicted weight memory for round-to-nearest, GPTQ and OmniQuant; for SqueezeLLM they are 0.79, 0.84, 0.94 and 1.12~GB.}",
     r"The sizes in the header are the predicted Hugging Face weight memory in GB, computed from the bits of the plan and not measured on a file, for round-to-nearest, GPTQ and OmniQuant; for SqueezeLLM they are 0.79, 0.84, 0.94 and 1.12~GB. Round-to-nearest, GPTQ and OmniQuant use groups of 128 weights. This is a separate run from Table~\ref{tab:ch5-quant-wo}, made on another GPU, so the perplexity of a technique can differ in the second decimal between the two tables (GPTQ with 4 bits in every layer: 10.63 here and 10.68 there).}"),
    ("equal-perplexity caption",
     r"\caption{Weight-only quantization in Hugging Face at equal perplexity: predicted weight memory in GB of the smallest plan of each kind that reaches the target validation perplexity (smaller is better). The targets are the perplexities of the score plans with 8 bits in 5 and in 11 layers. Inverse and random plans were built with 5 and with 11 layers at 8 bits; none: no such plan reaches the target.}",
     r"\caption{Weight-only quantization in Hugging Face at equal perplexity: predicted Hugging Face weight memory in GB of the smallest plan of each kind that reaches the target validation perplexity (smaller is better). The targets are the perplexities of the score plans with 8 bits in 5 and in 11 layers. The candidates are the plans of Table~\ref{tab:ch5-equal}: inverse and random plans with 5 and with 11 layers at 8 bits and 4 bits in the rest, so every size in this table is one of the sizes of Table~\ref{tab:ch5-equal}; none: no such plan reaches the target.}"),
    ("ablation: ratio of which model",
     r"In the rows with pruning, both are pruned with unstructured pruning at a ratio of 0.082 in the layers below their threshold, which removes 5.6 percent of the weights.",
     r"In the rows with pruning, both are pruned with unstructured pruning at a ratio of 0.082 in the layers below their threshold, which removes 5.6 percent of the weights. This ratio is the value that the search chose for the OmniQuant model; the round-to-nearest final model itself has a ratio of 0."),
    ("ablation caption",
     r"vLLM was measured on the model before the KV-cache step, so rows that differ only in KV share their vLLM values. Lower is better except for accuracy.}" + "\n" + r"\label{tab:ch5-ablation}",
     r"vLLM was measured on the model before the KV-cache step, so rows that differ only in KV share their vLLM values. This table was measured in a separate session from Table~\ref{tab:ch5-finals}, so its latencies (FP16: 2.80 and 2.81~ms per token) are compared only within the table. Lower is better except for accuracy.}" + "\n" + r"\label{tab:ch5-ablation}"),
    ("ablation columns",
     r"\begin{tabularx}{\textwidth}{>{\raggedright\arraybackslash}p{1.1cm}>{\raggedright\arraybackslash}p{1.5cm}>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X}",
     r"\begin{tabularx}{\textwidth}{>{\raggedright\arraybackslash}p{1.1cm}>{\raggedright\arraybackslash}p{1.4cm}>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X}"),
    ("ablation header",
     r"\textbf{Row} & \textbf{Stages} & HF perplexity & ARC-Easy & PIQA & Hella\-Swag & Wino\-Grande & Mean accuracy & vLLM file (GB) & Peak memory (GB) & Decode (ms per token) \\",
     r"\textbf{Row} & \textbf{Stages} & HF perplexity & vLLM perplexity & ARC-Easy & PIQA & Hella\-Swag & Wino\-Grande & Mean accuracy & vLLM file (GB) & Peak memory (GB) & Decode (ms per token) \\"),
    ("ablation block 1 title",
     r"\multicolumn{11}{l}{\textbf{Round-to-nearest (threshold 0.800), SnapKV}} \\",
     r"\multicolumn{12}{l}{\textbf{Round-to-nearest (threshold 0.800), SnapKV}} \\"),
    ("ablation block 2 title",
     r"\multicolumn{11}{l}{\textbf{OmniQuant (threshold 0.857), InfiniGen}} \\",
     r"\multicolumn{12}{l}{\textbf{OmniQuant (threshold 0.857), InfiniGen}} \\"),
    ("ab r1", r"Baseline & none & 10.18 & 0.548 & 0.745 & 0.604 & 0.603 & 0.625 & 2.200 & 3.77 & 2.80 \\", r"Baseline & none & 10.18 & 10.18 & 0.548 & 0.745 & 0.604 & 0.603 & 0.625 & 2.200 & 3.77 & 2.80 \\"),
    ("ab r2", r"E1 & Q & 10.44 & 0.548 & 0.739", r"E1 & Q & 10.44 & 11.10 & 0.548 & 0.739"),
    ("ab r3", r"E2 & P & 10.18 & 0.548 & 0.746", r"E2 & P & 10.18 & 10.18 & 0.548 & 0.746"),
    ("ab r4", r"E3 & KV & 10.82 & 0.332", r"E3 & KV & 10.82 & 10.18 & 0.332"),
    ("ab r5", r"E4 & Q + P & 10.44 & 0.548", r"E4 & Q + P & 10.44 & 11.10 & 0.548"),
    ("ab r6", r"E5 & Q + KV & 11.11 & 0.325", r"E5 & Q + KV & 11.11 & 11.10 & 0.325"),
    ("ab r7", r"E6 & Q + P + KV & 11.11 & 0.325", r"E6 & Q + P + KV & 11.11 & 11.10 & 0.325"),
    ("ab r8", r"Baseline & none & 10.18 & 0.548 & 0.745 & 0.604 & 0.603 & 0.625 & 2.200 & 3.77 & 2.81 \\", r"Baseline & none & 10.18 & 10.18 & 0.548 & 0.745 & 0.604 & 0.603 & 0.625 & 2.200 & 3.77 & 2.81 \\"),
    ("ab r9", r"E1 & Q & 11.25 & 0.529", r"E1 & Q & 11.25 & 12.96 & 0.529"),
    ("ab r10", r"E2 & P & 10.18 & 0.548 & 0.745", r"E2 & P & 10.18 & 10.18 & 0.548 & 0.745"),
    ("ab r11", r"E3 & KV & 10.36 & 0.464", r"E3 & KV & 10.36 & 10.18 & 0.464"),
    ("ab r12", r"E4 & Q + P & 11.25 & 0.529", r"E4 & Q + P & 11.25 & 12.96 & 0.529"),
    ("ab r13", r"E5 & Q + KV & 11.47 & 0.432", r"E5 & Q + KV & 11.47 & 12.96 & 0.432"),
    ("ab r14", r"E6 & Q + P + KV & 11.47 & 0.432", r"E6 & Q + P + KV & 11.47 & 12.96 & 0.432"),
    ("published caption",
     r"The perplexity of this work is the Hugging Face value on the validation set. Lower is better for the change in perplexity; a smaller loss of accuracy is better.}",
     r"The perplexity of this work is the Hugging Face value on the validation set, for TinyLlama-1.1B-Chat-v1.0 and windows of 512 tokens. QK-Wanda evaluates windows of 2{,}048 tokens, and Thanos reports the WikiText-2 perplexity of its own uncompressed TinyLlama; the uncompressed values (10.18, 7.77 and 7.97) are therefore not comparable, and only the change against each study's own uncompressed model is compared. Lower is better for the change in perplexity; a smaller loss of accuracy is better.}"),

    # ---- summary table and limitations -------------------------------------------------------------
    ("summary table",
     r"\section{Limitations of the Evidence}" + "\n" + r"\label{sec:ch5-limits}",
     r"""Table~\ref{tab:ch5-claims} collects the main claims of this chapter, the result that supports or rejects each of them and what follows from it.

\begin{table}[htbp]
\centering
\footnotesize
\caption{Summary of the claims tested in this chapter.}
\label{tab:ch5-claims}
\renewcommand{\arraystretch}{1.2}
\begin{tabularx}{\textwidth}{>{\raggedright\arraybackslash}p{3.4cm}>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}p{4.0cm}}
\hline
\textbf{Claim or hypothesis} & \textbf{Metric or ablation result} & \textbf{Takeaway} \\
\hline
Layer sensitivity is uneven & Five of the 22 layers have a score above 10 and two of them above 300; the other 17 are between 1.4 and 5.7 & A few layers need protection \\
The score predicts the damage of compressing one layer & Spearman correlations of 0.04 to 0.54 & Only a weak to moderate predictor for a single layer \\
At equal size, the score chooses better layers & Lower perplexity than the inverse plan in 8 of 8 comparisons and than every random plan in 6 of 8 (Table~\ref{tab:ch5-equal}) & Better than inverse and random allocation \\
At equal perplexity, the score plan is smaller & As small as or smaller than inverse and random plans in every case (Table~\ref{tab:ch5-equalppl}) & Same conclusion from the other side \\
The plan beats 4 bits in every layer at equal size & Not supported: 8 bits in 5 layers with 3 bits in the rest gives 12.55 against 10.97 for round-to-nearest & The plan trades size for quality \\
Pruning helps in the engines & Ratio 0.082: no change after 4-bit rounding. Levels of 30 to 50 percent alone: perplexity 10.66 to 14.12, file and latency unchanged & No gain in size or speed without sparse storage or kernels \\
Quantization gives the gains in the engine & Rows E1 of Table~\ref{tab:ch5-ablation}: file 2.200 to 0.898~GB, mean accuracy 0.624 against 0.625 & Weight-only quantization gives the size and speed gains \\
The KV-cache step costs accuracy & Rows E3: mean accuracy 0.497 (SnapKV) and 0.562 (InfiniGen) against 0.625, in Hugging Face & The accuracy loss comes from this step, in the harsh setting used here \\
\hline
\end{tabularx}
\end{table}

\section{Limitations of the Evidence}
\label{sec:ch5-limits}"""),
    ("limitations in three groups",
     r"The results hold for one model, TinyLlama, and each configuration was run once, so small differences between rows should not be over-read. Most techniques are simplified re-implementations (Section~\ref{sec:ch1-scope}), and their numbers are not the numbers of the original methods. Standard and Our method differ in size in the quantization and pruning experiments; the comparisons at equal size are the same-size pruning plan and, for four weight techniques in Hugging Face, the plans of Table~\ref{tab:ch5-equal}. The cache memory of the KV-cache techniques is computed from the plan and not measured in an engine, and the KV-cache techniques could not be exported. The eviction techniques drop tokens while the scored text is still being read, a harsher setting than the published one, so their perplexity and accuracy are results for this setting. Latency was measured at a batch of one with a prompt of 128 tokens and 64 generated tokens, on two GPUs. Accuracy was measured for the final models and for the stage ablation only. In the searches, the number of tries is small compared with the size of the search space, and a search that found no try within the limits does not show that no such configuration exists.",
     r"""The limits of the evidence are of three kinds.

\textbf{Simulation and serving engine.} The KV-cache techniques could not be exported, so the three stages are evaluated together only in Hugging Face, and the gains measured in the engines are those of quantization. The cache memory of the KV-cache techniques is computed from the plan and not measured in an engine. The export rounds the weights again, and the searches that gave the final models checked the perplexity limit before export. Task accuracy was measured in Hugging Face and not on the exported models. Most techniques are simplified re-implementations (Section~\ref{sec:ch1-scope}), and their numbers are not the numbers of the original methods.

\textbf{Search budget, repeated runs and models.} In the searches, the number of tries is small compared with the size of the search space, and a search that found no try within the limits does not show that no such configuration exists. Each configuration was run once, so small differences between rows should not be over-read; the latency of the same model differed by up to about 10 percent between sessions (FP16: 2.54 and 2.80~ms per token). The results hold for one model, TinyLlama. Latency was measured at a batch of one with a prompt of 128 tokens and 64 generated tokens, on two GPUs.

\textbf{Perplexity and task accuracy.} The searches used perplexity and latency as limits and not task accuracy, which was measured for the final models and for the stage ablation only. The eviction techniques drop tokens while the scored text is still being read, a harsher setting than the published one, so their perplexity and accuracy are results for this setting. Standard and Our method differ in size in the quantization and pruning experiments; the comparisons at equal size are the same-size pruning plan and, for four weight techniques in Hugging Face, the plans of Table~\ref{tab:ch5-equal}."""),

    # ---- future work -------------------------------------------------------------------------------
    ("future work: added experiments",
     r"  \item \textbf{Accuracy in the requirement.} Adding a task accuracy as a limit or as an objective of the search would address the loss of accuracy seen in every final model.",
     r"""  \item \textbf{Accuracy in the requirement.} Adding a task accuracy as a limit or as an objective of the search would address the loss of accuracy seen in every final model.
  \item \textbf{Quality after export.} Measuring task accuracy on the exported models, and checking the perplexity limit of every search after export, would show how much of the simulated quality reaches the engine.
  \item \textbf{A score that knows the compression.} Comparing the bypass score with the measured loss of rounding each layer to 4 and 3 bits, and testing a score that combines the two, would show whether the allocation can be made more reliable.
  \item \textbf{Repeated runs.} Repeating the main searches several times would give the variation between runs."""),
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
