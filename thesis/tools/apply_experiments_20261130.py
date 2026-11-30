"""Results of the advisor experiments of 29-30 Nov 2026 (quality after export, engine KV cache at
long contexts and larger batches, 3-bit damage per layer, unstructured pruning in the search)
added to the paper and to the thesis.

    python apply_experiments_20261130.py paper  <paper.tex>              <output.tex>
    python apply_experiments_20261130.py thesis <thesis-single-file.tex> <output.tex>

Each old text must occur the stated number of times (once unless given), otherwise nothing is
written. Sources of the numbers: branch advisor-20261129-data, thesis/data/advisor-20261129/
(export_quality.csv, kv_bench.csv, layer_damage.csv, spearman.csv).
"""
import sys
from pathlib import Path

# ---- text shared by the paper and the thesis ----------------------------------------------------

THREE_BIT = (
    r" A second run added 3-bit rounding (round-to-nearest, groups of 128): its correlation with {skip} is 0.42"
    r" on the calibration text and 0.51 on the validation set, and the correlation between the 4-bit and the"
    r" 3-bit damage is 0.70 and 0.69. On the validation set, layers 2, 7 and 21 are among the four layers most"
    r" damaged by {skip} and are the three most damaged by 3-bit rounding (the largest rise is 0.37, in"
    r" layer~21), while layer~0 rises by only 0.035 at 3 bits. The rounding damage of a layer agrees more with"
    r" itself across bit widths than with {skip}."
)

EXPORT_TEXT = (
    r"Table~\ref{{{tab}}} measures the same quantized models after export, without the KV-cache step, in vLLM"
    r" and in llama.cpp. vLLM scores the same task questions as Hugging Face, as the same token sequences. The"
    r" uncompressed model has the same mean accuracy in both (0.6251 and 0.6250), so the two ways of scoring"
    r" agree, and a difference in the quantized rows comes from the export. The export lowers the mean accuracy"
    r" by 0.003 for round-to-nearest (0.624 to 0.620), mostly on ARC-Easy (0.548 to 0.536), and by 0.010 for"
    r" OmniQuant (0.613 to 0.603), mostly on PIQA, HellaSwag and WinoGrande (0.012 to 0.013 each). The llama.cpp"
    r" files, with each decoder layer at its planned number of bits, give the same order of perplexity: 8.12,"
    r" 8.40 and 9.21. Pruning at the ratio of 0.082 changes none of these numbers after 4-bit rounding. A model"
    r" that meets the perplexity limit in simulation can therefore exceed it after export, as the OmniQuant"
    r" model does, while the loss of task accuracy from the export itself is small."
)

EXPORT_TABLE = r"""
\begin{{table}}[{pos}]
{centering}\caption{{Quality of the same quantized models in Hugging Face and after export, without the KV-cache step (rows E1 of Table~\ref{{{ablation}}}; with pruning at a ratio of 0.082 the values are the same). Validation perplexity (lower is better) and mean accuracy on ARC-Easy, PIQA, HellaSwag and WinoGrande (higher is better). vLLM scores the same questions as Hugging Face. llama.cpp scores only the second half of each window, so its perplexity is compared between rows only, and its task accuracy was not measured.}}
\label{{{tab}}}
\scriptsize
\renewcommand{{\arraystretch}}{{1.15}}
\begin{{tabularx}}{{\textwidth}}{{>{{\raggedright\arraybackslash}}X>{{\raggedright\arraybackslash}}p{{1.3cm}}>{{\raggedright\arraybackslash}}p{{1.3cm}}>{{\raggedright\arraybackslash}}p{{1.5cm}}>{{\raggedright\arraybackslash}}p{{1.5cm}}>{{\raggedright\arraybackslash}}p{{1.5cm}}}}
\hline
 & \multicolumn{{3}}{{l}}{{\textbf{{Perplexity}}}} & \multicolumn{{2}}{{l}}{{\textbf{{Mean accuracy}}}} \\
\textbf{{Model}} & HF & vLLM & llama.cpp & HF & vLLM \\
\hline
FP16 & 10.18 & 10.18 & 8.12 & 0.625 & 0.625 \\
Round-to-nearest ($\tau$ 0.800), weights only & 10.44 & 11.10 & 8.40 & 0.624 & 0.620 \\
OmniQuant ($\tau$ 0.857), weights only & 11.25 & 12.96 & 9.21 & 0.613 & 0.603 \\
\hline
\end{{tabularx}}
\end{{table}}
"""

KV_LONG_TEXT = (
    r"At a batch of one and short texts a compressed cache saves little memory and costs time."
    r" Table~\ref{{{tab}}} measures the two final models, built without their KV-cache step, with longer contexts"
    r" and larger batches: contexts of 512, 2{{,}}048 and 4{{,}}096 tokens, batches of 1, 8 and 32 sequences and"
    r" 128 generated tokens per sequence, with the vLLM cache fixed at 4~GiB. TinyLlama was trained on"
    r" 2{{,}}048 tokens, so the rows with 4{{,}}096 tokens measure memory and speed only. In vLLM the 8-bit cache"
    r" fits twice as many sequences into the 4~GiB at every length (90 against 45 at 4{{,}}096 tokens). At a"
    r" batch of one it decodes 17 to 23 percent slower than the 16-bit cache; at a batch of 32 it is 8 and 14"
    r" percent faster at 2{{,}}048 and 4{{,}}096 tokens and 15 percent slower at 512 tokens. In llama.cpp the 4-bit"
    r" cache needs 0.28 times the memory of the 16-bit cache, but it decodes more slowly at every batch above"
    r" one, by up to 44 percent (1{{,}}960 against 3{{,}}523 tokens per second at 4{{,}}096 tokens and a batch of"
    r" 32). The decode speeds of the OmniQuant model are within 6 percent of those of the round-to-nearest"
    r" model. The gain of a compressed cache is therefore room for more or longer sequences in the same"
    r" memory; whether it is also faster depends on the engine and on the batch."
)

KV_LONG_TABLE = r"""
\begin{{table}}[{pos}]
{centering}\caption{{Engine KV caches with longer contexts and larger batches, round-to-nearest model without its KV-cache step, 128 generated tokens per sequence. Each cell gives the 16-bit cache first and the compressed cache second (vLLM: 8 bits; llama.cpp: 4 bits). Sequences: how many sequences of this length fit in the vLLM cache of 4~GiB (more is better). Cache: KV memory that a batch of 32 needs (smaller is better). Decode: generated tokens per second for all sequences together (more is better). Contexts of 4{{,}}096 tokens are longer than the 2{{,}}048 tokens that TinyLlama was trained on and measure memory and speed only.}}
\label{{{tab}}}
\scriptsize
\renewcommand{{\arraystretch}}{{1.15}}
\begin{{tabularx}}{{\textwidth}}{{>{{\raggedright\arraybackslash}}p{{1.1cm}}>{{\raggedright\arraybackslash}}X>{{\raggedright\arraybackslash}}X>{{\raggedright\arraybackslash}}X>{{\raggedright\arraybackslash}}X>{{\raggedright\arraybackslash}}X>{{\raggedright\arraybackslash}}X>{{\raggedright\arraybackslash}}X}}
\hline
 & \multicolumn{{4}}{{l}}{{\textbf{{vLLM: 16-bit / 8-bit cache}}}} & \multicolumn{{3}}{{l}}{{\textbf{{llama.cpp: 16-bit / 4-bit cache}}}} \\
\textbf{{Context (tokens)}} & Sequences & Cache, batch 32 (GB) & Decode, batch 1 & Decode, batch 32 & Cache, batch 32 (GB) & Decode, batch 1 & Decode, batch 32 \\
\hline
512 & 297 / 595 & 0.46 / 0.23 & 497 / 390 & 11{{,}}153 / 9{{,}}469 & 0.55 / 0.16 & 416 / 417 & 4{{,}}554 / 3{{,}}698 \\
2{{,}}048 & 87 / 175 & 1.57 / 0.78 & 503 / 388 & 8{{,}}557 / 9{{,}}224 & 1.66 / 0.47 & 456 / 416 & 4{{,}}112 / 2{{,}}676 \\
4{{,}}096 & 45 / 90 & 3.05 / 1.52 & 479 / 397 & 6{{,}}681 / 7{{,}}649 & 3.14 / 0.88 & 443 / 388 & 3{{,}}523 / 1{{,}}960 \\
\hline
\end{{tabularx}}
\end{{table}}
"""

PRUNE_IN_SEARCH = (
    r" Unstructured pruning is kept in the search space because the search can set its ratio to zero, as it did"
    r" for the main result."
)


# shorter versions for the paper, which has a 20-page limit; the table carries the numbers
EXPORT_TEXT_PAPER = (
    r"The column vLLM accuracy of Table~\ref{tab:ablation} gives the mean accuracy after export, scored in vLLM"
    r" on the same token sequences as in Hugging Face (FP16: 0.6251 and 0.6250). The export lowers it only from"
    r" 0.624 to 0.620 for round-to-nearest and from 0.613 to 0.603 for OmniQuant; the llama.cpp files give the"
    r" same order of perplexity (8.12, 8.40 and 9.21, compared between rows only, since llama.cpp scores half of"
    r" each window). A model can therefore meet the perplexity limit in simulation and exceed it after export,"
    r" while the export costs little accuracy."
)

KV_LONG_TEXT_PAPER = (
    r"At a batch of one and short texts a compressed cache saves little memory and costs time. With contexts of"
    r" 512, 2{,}048 and 4{,}096 tokens, batches of 1, 8 and 32, 128 generated tokens and a vLLM cache of 4~GiB"
    r" (beyond 2{,}048 tokens, the trained length, memory and speed only), the 8-bit cache of vLLM fits twice as"
    r" many sequences at every length (90 against 45 at 4{,}096 tokens). At a batch of 32 it decodes 8 and 14"
    r" percent faster at 2{,}048 and 4{,}096 tokens, but 15 to 23 percent slower at a batch of one or with 512"
    r" tokens. The 4-bit cache of llama.cpp needs 0.28 times the memory (0.88 against 3.14~GB for 32 sequences"
    r" of 4{,}096 tokens) but decodes up to 44 percent more slowly above a batch of one; the OmniQuant model is"
    r" within 6 percent of these speeds. The gain is room for more or longer sequences; speed depends on the"
    r" engine and the batch."
)

# the paper's stage-ablation table gets a column with the mean accuracy of the exported checkpoint in vLLM
# (export_quality.csv; rows that differ only in KV share the vLLM values, as the other vLLM columns do)
VLLM_ACC = [
    ("Baseline & none & 10.18 & 10.18 & 0.548 & 0.745 & 0.604 & 0.603 & 0.625 & 2.200 & 3.77 & 2.80", "0.625"),
    ("E1 & Q & 10.44 & 11.10 & 0.548 & 0.739 & 0.598 & 0.609 & 0.624 &", "0.620"),
    ("E2 & P & 10.18 & 10.18 & 0.548 & 0.746 & 0.606 & 0.605 & 0.626 &", "0.626"),
    ("E3 & KV & 10.82 & 10.18 & 0.332 & 0.632 & 0.521 & 0.504 & 0.497 &", "0.625"),
    ("E4 & Q + P & 10.44 & 11.10 & 0.548 & 0.739 & 0.598 & 0.609 & 0.624 &", "0.620"),
    ("E5 & Q + KV & 11.11 & 11.10 & 0.325 & 0.630 & 0.516 & 0.510 & 0.495 &", "0.620"),
    ("E6 & Q + P + KV & 11.11 & 11.10 & 0.325 & 0.630 & 0.516 & 0.510 & 0.495 &", "0.620"),
    ("Baseline & none & 10.18 & 10.18 & 0.548 & 0.745 & 0.604 & 0.603 & 0.625 & 2.200 & 3.77 & 2.81", "0.625"),
    ("E1 & Q & 11.25 & 12.96 & 0.529 & 0.742 & 0.586 & 0.594 & 0.613 &", "0.603"),
    ("E2 & P & 10.18 & 10.18 & 0.548 & 0.745 & 0.606 & 0.605 & 0.626 &", "0.626"),
    ("E3 & KV & 10.36 & 10.18 & 0.464 & 0.694 & 0.584 & 0.505 & 0.562 &", "0.625"),
    ("E4 & Q + P & 11.25 & 12.96 & 0.529 & 0.742 & 0.586 & 0.594 & 0.613 &", "0.603"),
    ("E5 & Q + KV & 11.47 & 12.96 & 0.432 & 0.689 & 0.565 & 0.526 & 0.553 &", "0.603"),
    ("E6 & Q + P + KV & 11.47 & 12.96 & 0.432 & 0.689 & 0.565 & 0.526 & 0.553 &", "0.603"),
]


def with_vllm_acc(row, acc):
    """Insert acc after the ninth cell (mean accuracy); a row given only up to that cell ends in '&'."""
    if row.endswith("&"):
        return f"{row} {acc} &"
    cells = row.split(" & ")
    return " & ".join(cells[:9] + [acc] + cells[9:])


ABLATION_COLUMN = [
    ("ablation: column spec",
     r"p{1.0cm}>{\raggedright\arraybackslash}p{1.4cm}>{\raggedright\arraybackslash}X",
     r"p{1.0cm}>{\raggedright\arraybackslash}p{1.4cm}>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X"),
    ("ablation: header",
     r"& Mean accuracy & vLLM file (GB)",
     r"& Mean accuracy & vLLM accuracy & vLLM file (GB)"),
    ("ablation: block titles", r"\multicolumn{12}{l}", r"\multicolumn{13}{l}", 2),
    ("ablation: caption",
     r"Perplexity on the validation set; accuracy measured in Hugging Face.",
     r"Perplexity on the validation set; the four task accuracies and their mean measured in Hugging Face; vLLM accuracy: mean accuracy of the exported checkpoint in vLLM, measured in a separate session."),
] + [("ablation row %d" % i, row, with_vllm_acc(row, acc)) for i, (row, acc) in enumerate(VLLM_ACC)]


def table(template, **kw):
    return template.format(**kw)


# ---- paper -----------------------------------------------------------------------------------------

PAPER = [
    ("abstract: accuracy after export",
     r"quantization alone leaves the mean accuracy on four tasks almost unchanged (0.624 and 0.613 against 0.625)",
     r"quantization alone leaves the mean accuracy on four tasks almost unchanged (0.624 and 0.613 against 0.625 in simulation, 0.620 and 0.603 on the exported checkpoints in vLLM)"),
    ("abstract: 3-bit",
     r"although the skipping score ranks the damage of rounding or pruning a single layer only weakly to moderately (Spearman 0.04 to 0.54).",
     r"although the skipping score ranks the damage of rounding a single layer to 8, 4 or 3 bits or pruning it only weakly to moderately (Spearman 0.04 to 0.54)."),
    ("metrics: accuracy after export",
     r"HellaSwag and WinoGrande \cite{sakaguchi2020winogrande}. Size is",
     r"HellaSwag and WinoGrande \cite{sakaguchi2020winogrande}, measured in Hugging Face and, without the KV-cache step, also on the exported checkpoint in vLLM. Size is"),
    ("5.3: export table and text",
     r"For the two models with rounded activations (11.23 against 12.09 and 11.44 against 11.46) no measurement without the KV-cache step was made.",
     r"For the two models with rounded activations (11.23 against 12.09 and 11.44 against 11.46) no measurement without the KV-cache step was made."
     "\n\n" + EXPORT_TEXT_PAPER),
    ("ablation: 3-bit",
     r"on the validation set it is 0.46, 0.51, 0.54 and 0.42. Rounding one layer to 8 bits",
     r"on the validation set it is 0.46, 0.51, 0.54 and 0.42. For 3 bits it is 0.42 and 0.51, while the 4-bit and the 3-bit damage agree at 0.70 and 0.69, and layer~0 rises by only 0.035 at 3 bits." + r" Rounding one layer to 8 bits"),
    ("pruning in the search",
     r"so it costs perplexity without a gain in size or speed in the engine.",
     r"so it costs perplexity without a gain in size or speed in the engine." + PRUNE_IN_SEARCH),
    ("kv engines: long contexts",
     r"At a batch of one and short texts a compressed cache saves little memory and costs time; its gain, more text in the same memory, was not measured with longer contexts or larger batches.",
     KV_LONG_TEXT_PAPER),
    ("claims: score row",
     r"Spearman correlation 0.04 to 0.41 on the calibration text and 0.42 to 0.54 on the validation set & Only a weak to moderate predictor for a single layer \\",
     r"Spearman correlation 0.04 to 0.42 on the calibration text and 0.42 to 0.54 on the validation set, for 8-, 4- and 3-bit rounding and two pruning criteria & Only a weak to moderate predictor for a single layer \\"),
    ("limitations: engine caches",
     r"the compressed caches measured in vLLM and llama.cpp are the engines' own methods, tested at a batch of one and with short texts.",
     r"the compressed caches measured in vLLM and llama.cpp are the engines' own methods, and their perplexity was measured only at a batch of one."),
    ("limitations: accuracy after export",
     r"Task accuracy was measured in Hugging Face and not on the exported model.",
     r"The accuracy of the final models with the KV-cache step exists only in simulation."),
    ("conclusion: export accuracy",
     r"the perplexity of an exported model could differ from its simulated value,",
     r"the perplexity of an exported model could differ from its simulated value while its task accuracy changed by at most 0.010,"),
    ("future work",
     r"Five further experiments follow directly from these limits. The first is to measure perplexity and task accuracy on the exported models and to check the perplexity limit of the search after export. The second is to test the compressed caches of the engines with longer contexts and larger batches, where their gain in memory and in the number of parallel requests should appear. The third is to compare the skipping score with the measured loss of rounding each layer to 4 and 3 bits and to test a score that combines the two. The fourth is to repeat the main searches several times and on a second model of another size or architecture. The fifth is to restrict unstructured pruning in the search to engines that can store or run sparse weights, and to add a task accuracy among the limits.",
     r"Three of the further experiments that these limits suggest were carried out here: the evaluation after export, the engine caches at longer contexts and larger batches, and the 3-bit damage of each layer. Three remain: repeating the main searches several times and on a second model of another size or architecture; testing a score that combines skipping with the measured rounding damage; and checking the perplexity limit after export in every search, restricting unstructured pruning to engines with sparse support and adding a task accuracy among the limits."),
]

# ---- thesis ----------------------------------------------------------------------------------------

THESIS = [
    ("abstract and executive summary: accuracy after export",
     r"with quantization alone the mean accuracy is 0.624 and 0.613 against 0.625.",
     r"with quantization alone the mean accuracy is 0.624 and 0.613 against 0.625 (0.620 and 0.603 on the exported checkpoints in vLLM).",
     2),
    ("executive summary: export",
     r"11.25 in Hugging Face and 12.96 in vLLM with OmniQuant, and 10.44 and 11.10 with round-to-nearest.",
     r"11.25 in Hugging Face and 12.96 in vLLM with OmniQuant, and 10.44 and 11.10 with round-to-nearest. The task accuracy changes less: 0.613 to 0.603 with OmniQuant and 0.624 to 0.620 with round-to-nearest."),
    ("checks: intro",
     r"A fourth measures a compressed KV cache in the engines.",
     r"A fourth measures a compressed KV cache in the engines, also with longer contexts and larger batches, and a fifth measures the quality of the quantized models after export."),
    ("checks: 3-bit",
     r"on the validation set it is 0.46, 0.51, 0.54 and 0.42. Rounding one layer to 8 bits",
     r"on the validation set it is 0.46, 0.51, 0.54 and 0.42." + THREE_BIT.format(skip="bypassing") + r" Rounding one layer to 8 bits"),
    ("checks: quality after export",
     r"\subsection{KV-cache Compression in the Engines}",
     r"\subsection{Quality after Export}" "\n\\label{sec:ch5-export}\n\n"
     + EXPORT_TEXT.format(tab="tab:ch5-export") + "\n"
     + table(EXPORT_TABLE, pos="htbp", centering="\\centering\n", ablation="tab:ch5-ablation", tab="tab:ch5-export")
     + "\n\\subsection{KV-cache Compression in the Engines}"),
    ("kv engines: long contexts",
     r"At a batch of one and short texts a compressed cache saves little memory and costs time; its gain, more text in the same memory, was not measured with longer contexts or larger batches.",
     KV_LONG_TEXT.format(tab="tab:ch5-kvlong") + "\n" + table(KV_LONG_TABLE, pos="htbp", centering="\\centering\n", tab="tab:ch5-kvlong")),
    ("pruning in the search",
     r"The ratio of 0.082 is the value chosen by the search, and it is too small to show what pruning does; larger ratios are covered by Section~\ref{sec:ch5-prune}.",
     r"The ratio of 0.082 is the value chosen by the search, and it is too small to show what pruning does; larger ratios are covered by Section~\ref{sec:ch5-prune}." + PRUNE_IN_SEARCH),
    ("RQ4: accuracy after export",
     r"A model should therefore be selected on measurements made in the engine that will serve it.",
     r"Task accuracy carries over better than perplexity: on the exported checkpoints the mean accuracy is 0.620 for round-to-nearest and 0.603 for OmniQuant, against 0.624 and 0.613 in Hugging Face (Section~\ref{sec:ch5-export}). A model should therefore be selected on measurements made in the engine that will serve it."),
    ("claims: score row",
     r"The score predicts the damage of compressing one layer & Spearman correlations of 0.04 to 0.54 & Only a weak to moderate predictor for a single layer \\",
     r"The score predicts the damage of compressing one layer & Spearman correlations of 0.04 to 0.54, for 8-, 4- and 3-bit rounding and two pruning criteria & Only a weak to moderate predictor for a single layer \\"),
    ("claims: export and engine cache rows",
     r"The KV-cache step costs accuracy & Rows E3:",
     r"The exported model keeps the simulated quality & Mean accuracy 0.624 to 0.620 (round-to-nearest) and 0.613 to 0.603 (OmniQuant); perplexity 10.44 to 11.10 and 11.25 to 12.96 (Table~\ref{tab:ch5-export}) & Accuracy changes little; check the perplexity limit after export \\" "\n"
     r"An engine's compressed cache helps & vLLM 8-bit: twice as many sequences at every length; llama.cpp 4-bit: 0.28 times the memory, slower above a batch of one (Table~\ref{tab:ch5-kvlong}) & The gain is capacity; speed depends on engine and batch \\" "\n"
     r"The KV-cache step costs accuracy & Rows E3:"),
    ("limitations: accuracy after export",
     r"Task accuracy was measured in Hugging Face and not on the exported models.",
     r"Task accuracy after export was measured for the quantized models without the KV-cache step; the accuracy of the final models with that step exists only in simulation. The engines' own compressed caches were tested for perplexity only at a batch of one and with short texts."),
    ("limitations: batch",
     r"Latency was measured at a batch of one with a prompt of 128 tokens and 64 generated tokens, on two GPUs.",
     r"Latency was measured at a batch of one with a prompt of 128 tokens and 64 generated tokens, on two GPUs; only the test of the engines' own caches also used contexts of up to 4{,}096 tokens and batches of up to 32."),
    ("conclusion 4: long contexts",
     r"the engines' own compressed caches held twice as many tokens in vLLM and were 3.6 times smaller in llama.cpp, at a cost in decode speed.",
     r"the engines' own compressed caches held twice as many tokens in vLLM and were 3.6 times smaller in llama.cpp, at a cost in decode speed at a batch of one. With contexts of up to 4{,}096 tokens and 32 sequences at once, the 8-bit cache of vLLM fitted twice as many sequences in the same memory and was up to 14 percent faster, while the 4-bit cache of llama.cpp was up to 44 percent slower."),
    ("conclusion 5: accuracy after export",
     r"The export can change the perplexity (for the OmniQuant model without its KV-cache step, 11.25 in Hugging Face and 12.96 in vLLM; for round-to-nearest, 10.44 and 11.10),",
     r"The export can change the perplexity (for the OmniQuant model without its KV-cache step, 11.25 in Hugging Face and 12.96 in vLLM; for round-to-nearest, 10.44 and 11.10), while the task accuracy changes by at most 0.010,"),
    ("future: limits after export",
     r"  \item \textbf{Quality after export.} Measuring task accuracy on the exported models, and checking the perplexity limit of every search after export, would show how much of the simulated quality reaches the engine.",
     r"  \item \textbf{Limits checked after export.} Checking the perplexity limit of every search on the exported model would keep a model that meets the limit only in simulation from becoming a final model."),
    ("future: combined score",
     r"  \item \textbf{A score that knows the compression.} Comparing the bypass score with the measured loss of rounding each layer to 4 and 3 bits, and testing a score that combines the two, would show whether the allocation can be made more reliable.",
     r"  \item \textbf{A score that knows the compression.} The bypass score agrees only moderately with the measured damage of rounding a layer to 4 or 3 bits (Section~\ref{sec:ch5-checks}). Testing a score that combines the two would show whether the allocation can be made more reliable."),
    ("future: engine caches",
     r"The compressed caches measured in vLLM and llama.cpp are the engines' own methods, at a batch of one and with short texts.",
     r"The compressed caches measured in vLLM and llama.cpp are the engines' own methods."),
]


def main():
    which, src, dst = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    changes = {"paper": PAPER + ABLATION_COLUMN, "thesis": THESIS}[which]
    t = src.read_bytes().decode("utf-8")
    for name, old, new, *count in changes:
        want = count[0] if count else 1
        n = t.count(old)
        if n != want:
            sys.exit(f"STOP: '{name}' found {n} times (expected {want}), nothing written")
        t = t.replace(old, new)
        print("done", name)
    dst.write_bytes(t.encode("utf-8"))


if __name__ == "__main__":
    main()
