# Run 1: does the layer-skipping score predict compression damage?

Commit 9c608a80f2f6dade1b9423d1792744ed45ff7bf4; model TinyLlama/TinyLlama-1.1B-Chat-v1.0; seed 0; written 2026-11-30 01:06:07 UTC.

22 decoder layers; each changed alone. Calibration text: wikitext2 train, 64 batches of 512 tokens (the text the score uses); model in float32 (as Stage 0 scores layers); validation: 333 windows of 512 tokens. Rounding: round-to-nearest, group 128, integer zero point. Pruning (where measured): 25% of each Linear's weights per output row, by magnitude and by Wanda (calibration inputs). Columns: skip, w4, w3.
Wall clock 1937 s.

| text | a | b | Spearman | layers |
|---|---|---|---|---|
| calib | skip | w4 | 0.180 | 22 |
| calib | skip | w3 | 0.420 | 22 |
| calib | w4 | w3 | 0.697 | 22 |
| val | skip | w4 | 0.509 | 22 |
| val | skip | w3 | 0.506 | 22 |
| val | w4 | w3 | 0.686 | 22 |
