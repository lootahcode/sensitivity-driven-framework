"""Write a WxAy (weights and activations) Stage 1 model as a compressed-tensors checkpoint, the format vLLM reads
for whole-number weights with whole-number activations: every decoder Linear is stored as packed integers
("pack-quantized", 2/4/8 bits, one FP16 scale per group of `group_size` inputs), and the config tells vLLM to
round that Linear's inputs to the layer's activation bits while the model runs (dynamic, symmetric, one scale per
token and group of `act_group_size` inputs). Each decoder layer gets its own config group, so every layer keeps
its own (weight bits, activation bits) pair; a layer with 16-bit activations is weight-only. Layers at 16-bit
weights, embeddings, norms and the output head stay FP16.

A WxAy model's weights are re-rounded onto the same symmetric grids as `gptq_export` (scale = 2 * max|w| /
(2^bits - 1)). A weight-only model (`export_weights`) keeps the grid each technique rounded onto instead (`own_grid`):
its scale and integer zero point per group are read back from the rounded weights and stored as they are
("symmetric": false, vLLM's zero-point kernels), so the file holds the same weights as the HF model. vLLM rounds activations its own way (symmetric, scale from each group's largest magnitude), not the asymmetric
min/max grid the HF model uses (`round_to_nearest`), nor a method's own static scales (RPTQ), so its perplexity is
comparable between rows, not with the HF perplexity. vLLM runs these layers only on its Humming kernels
(`linear_backend="humming"`); its default kernels would skip the activation rounding without a word.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from sdf.eval.gptq_export import pack, save_tensors, symmetric_grid
from sdf.stage0.activation import ActivationLayerPlan, ActivationPlan
from sdf.stage0.planner import CompressionPlan, require_bits_only

BITS = (2, 4, 8)  # pack-quantized widths that fill an int32 exactly
ACT_BITS = (4, 8)  # activation widths vLLM has kernels for (Humming W*A8 and W*A4)


def pack_rows(q: torch.Tensor, bits: int) -> torch.Tensor:
    """q (out, in), values 0..2^bits-1 -> int32 (out, in * bits / 32), packed along the input dimension, low bits
    first: compressed-tensors' pack_to_int32 layout (it stores signed values plus 2^(bits-1), i.e. these). The
    same words as the GPTQ packing, laid along the other axis."""
    if bits not in BITS:
        raise ValueError(f"{bits}-bit values have no compressed-tensors packing here (only {BITS})")
    return torch.from_numpy(pack(q.T.numpy(), bits).T.copy())


def quantize_linear(weight: torch.Tensor, bits: int, group_size: int) -> dict[str, torch.Tensor]:
    """compressed-tensors tensors of one Linear weight (out, in): weight_packed (out, in*bits/32) int32,
    weight_scale (out, groups) FP16, weight_shape [out, in]."""
    q, scale = symmetric_grid(weight, bits, group_size)
    return {"weight_packed": pack_rows(q.cpu(), bits), "weight_scale": scale.half().cpu().contiguous(),
            "weight_shape": torch.tensor(weight.shape, dtype=torch.int64)}


def own_grid(weight: torch.Tensor, bits: int, group_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                                                                        torch.Tensor]:
    """(q, scale, zero, kept) of one rounded Linear weight (out, in): the `bits` grid each group of `group_size`
    inputs already lies on, read back from its values. A technique that rounds onto (q - zero) * scale with a whole
    zero point (RTN, GPTQ, OmniQuant, EfficientQAT with weight_zero_point "int"; pruned weights are its zero) leaves
    every group's values on whole multiples of one step: the step is the smallest gap between two values (or a
    half, third or quarter of it, when neighbouring levels are unused), refined by least squares on all gaps between
    sorted values (whole multiples of it; the FP16 values put the smallest gap a few percent off) and then on the
    values, and it is kept when every value is on a multiple up to its FP16 storage and the multiples fit 2^bits
    levels with a zero point in 0..2^bits-1. A group that fails (a non-uniform grid, e.g. AWQ's column scales or
    SqueezeLLM's centroids, a float zero point, or BF16 weights, whose storage is coarser) is
    re-rounded onto its min/max grid with a whole zero point. q (out, in) in 0..2^bits-1, scale (out, groups) as
    FP16 values, zero (out, groups) whole numbers, kept (out, groups) True where the group's own grid was kept;
    weight ~ (q - zero) * scale."""
    out_f, in_f = weight.shape
    g = in_f if group_size <= 0 else group_size  # -1: one group per row
    if in_f % g or in_f % 32 or out_f % 32:
        raise ValueError(f"shape {tuple(weight.shape)} does not fit group size {group_size} and 32-wide packing")
    top = 2 ** bits - 1
    w = weight.detach().double().reshape(out_f, in_f // g, g)
    if not torch.isfinite(w).all():
        raise ValueError("the weights hold NaN or infinite values; nothing to export")
    v = w.sort(-1).values
    gaps = v.diff(dim=-1)
    tol = 1e-6 * v.abs().amax(-1, keepdim=True).clamp(min=1e-30)  # equal levels give equal values; this only skips
    gap = torch.where(gaps > tol, gaps, torch.inf).amin(-1, keepdim=True)  # the FP16 noise of a recomputed copy
    scale = torch.ones_like(gap)
    k = torch.zeros_like(w)
    kept = torch.zeros(gap.shape, dtype=torch.bool, device=w.device)
    one_level = torch.isinf(gap)  # every value equal (e.g. all pruned): any step holds it
    single = v[..., :1].abs()
    scale = torch.where(one_level, torch.where(single > 0, single, torch.ones_like(single)), scale)
    k = torch.where(one_level, (w / scale).round(), k)
    kept |= one_level
    zero = torch.where(one_level, (-k).clamp(min=0), torch.zeros_like(gap))
    for n in (1, 2, 3, 4):
        s = gap / n
        for most in (4, 32, None):  # fit on the gaps between sorted values, small ones first: a step a few
            m = (gaps / s).round()  # percent off names a gap of a few steps right, not one of 100 steps
            if most is not None:
                m = torch.where(m <= most, m, 0)
            fit = (m * gaps).sum(-1, keepdim=True) / (m * m).sum(-1, keepdim=True).clamp(min=1)
            s = torch.where((m != 0).any(-1, keepdim=True), fit, s)
        kn = (w / s).round()  # then on the values themselves, the most exact
        fit = (kn * w).sum(-1, keepdim=True) / (kn * kn).sum(-1, keepdim=True).clamp(min=1)
        s = torch.where((kn != 0).any(-1, keepdim=True), fit, s)
        kn = (w / s).round()
        zn = (-kn.amin(-1, keepdim=True)).clamp(min=0)  # the lowest level used becomes q = 0 (0 when all positive)
        # within the FP16 storage of each value (2^-11 of it) and of the step: a float zero point, a few percent of
        # a step off the multiples, fails here and is re-rounded rather than moved silently
        on_grid = ((w - kn * s).abs() <= 2 ** -10 * w.abs() + 0.02 * s).all(-1, keepdim=True)
        new = on_grid & (zn <= top) & (kn.amax(-1, keepdim=True) + zn <= top) & ~kept & torch.isfinite(s) & (s > 0)
        scale, k, zero = torch.where(new, s, scale), torch.where(new, kn, k), torch.where(new, zn, zero)
        kept = kept | new
    lo = zero.clone()
    # groups that are not on a uniform grid: min/max grid with a whole zero point (as round_to_nearest int_zero)
    rest = ~kept
    if rest.any():
        mn, mx = w.amin(-1, keepdim=True).clamp(max=0), w.amax(-1, keepdim=True).clamp(min=0)
        rs = ((mx - mn) / top).clamp(min=2 ** -24)  # stays above 0 as FP16
        rz = (-mn / rs).round().clamp(0, top)
        scale, zero = torch.where(rest, rs, scale), torch.where(rest, rz, lo)
    scale = scale.half().double()  # the file stores FP16 scales
    q = (torch.where(kept, k, (w / scale).round()) + zero).clamp(0, top)
    return (q.reshape(out_f, in_f).to(torch.int32), scale[..., 0].float(), zero[..., 0].to(torch.int32),
            kept[..., 0])


def quantize_linear_own(weight: torch.Tensor, bits: int, group_size: int) -> dict[str, torch.Tensor]:
    """compressed-tensors tensors of one rounded Linear weight on its own grids (`own_grid`): weight_packed
    (out, in*bits/32) int32, weight_scale (out, groups) FP16, weight_zero_point (out*bits/32, groups) int32 packed
    along the outputs (vLLM unpacks it with unpack_cols on its transpose), weight_shape [out, in]."""
    q, scale, zero, _ = own_grid(weight, bits, group_size)
    return {"weight_packed": pack_rows(q.cpu(), bits), "weight_scale": scale.half().cpu().contiguous(),
            "weight_zero_point": torch.from_numpy(pack(zero.cpu().numpy(), bits)),
            "weight_shape": torch.tensor(weight.shape, dtype=torch.int64)}


def _layer_regex(i: int) -> str:
    return rf"re:.*layers\.{i}\..*"


def quant_config(weights: CompressionPlan, acts: ActivationPlan | None, group_size: int, act_group_size: int,
                 baseline_bits: int = 16, symmetric: bool = True) -> dict[str, Any]:
    """The `quantization_config` vLLM reads: one config group per decoder layer below `baseline_bits` weights,
    every other layer and the output head in `ignore`. acts=None: weights only (16-bit activations everywhere).
    symmetric=False: the weights carry a zero point per group (`quantize_linear_own`)."""
    if acts is None:
        acts = ActivationPlan(tuple(ActivationLayerPlan(lp.layer, baseline_bits, True) for lp in weights.layers),
                              "uniform")
    if len(weights.layers) != len(acts.layers):
        raise ValueError(f"{len(weights.layers)} weight layers but {len(acts.layers)} activation layers")
    groups: dict[str, Any] = {}
    ignore = ["lm_head"]
    for w, a in zip(weights.layers, acts.layers):
        if w.bit_width >= baseline_bits:
            if a.act_bits < baseline_bits:
                raise ValueError(f"layer {w.layer}: 16-bit weights with {a.act_bits}-bit activations have no "
                                 "vLLM scheme (its activation rounding needs whole-number weights)")
            ignore.append(_layer_regex(w.layer))
            continue
        group: dict[str, Any] = {
            "targets": [_layer_regex(w.layer)],
            "weights": {"num_bits": w.bit_width, "type": "int", "symmetric": symmetric, "dynamic": False,
                        **({"strategy": "group", "group_size": group_size} if group_size > 0
                           else {"strategy": "channel"})},  # -1: one group per row (vLLM: per channel)
            "input_activations": None}
        if a.act_bits < baseline_bits:
            if a.act_bits not in ACT_BITS:
                raise ValueError(f"layer {w.layer}: vLLM rounds activations only to {ACT_BITS} bits, not "
                                 f"{a.act_bits}")
            group["input_activations"] = {"num_bits": a.act_bits, "type": "int", "symmetric": True, "dynamic": True,
                                          "strategy": "group", "group_size": act_group_size}
        groups[f"layer_{w.layer}"] = group
    return {"quant_method": "compressed-tensors", "format": "pack-quantized", "config_groups": groups,
            "ignore": ignore, "quantization_status": "compressed"}


def has_online_rotation(model: nn.Module) -> bool:
    """True when the model rotates some Linear input while it runs (QuaRot / SpinQuant before down_proj): a saved
    checkpoint holds only the weights, so a backend would run it without the rotation and get it wrong."""
    return any(hasattr(m, "online_rotation") for m in model.modules())


def export(model: nn.Module, tokenizer: Any, weights: CompressionPlan, acts: ActivationPlan, group_size: int,
           act_group_size: int, out_dir: Path, baseline_bits: int = 16) -> float:
    """Save `model` under the joint plan (weights, acts) to out_dir; returns the checkpoint size in GB."""
    require_bits_only(weights, "the compressed-tensors export")
    if has_online_rotation(model):
        raise ValueError("the model rotates inputs while it runs (QuaRot/SpinQuant); a saved checkpoint cannot hold "
                         "that rotation")
    qc = quant_config(weights, acts, group_size, act_group_size, baseline_bits)  # validates before writing
    if not qc["config_groups"]:
        raise ValueError(f"no layer below {baseline_bits} bits; nothing to export in compressed-tensors format")
    bits_of = {lp.layer: lp.bit_width for lp in weights.layers}
    save_tensors(model, bits_of, baseline_bits, quantize_linear, group_size, out_dir)
    cfg = model.config.to_dict()
    cfg["quantization_config"] = qc
    cfg["torch_dtype"] = "float16"
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    tokenizer.save_pretrained(out_dir)
    return (out_dir / "model.safetensors").stat().st_size / 1e9


def export_weights(model: nn.Module, tokenizer: Any, plan: CompressionPlan, group_size: int, out_dir: Path,
                   baseline_bits: int = 16) -> float:
    """Save a weight-only (bits-only plan) model to out_dir with every group on the grid its technique rounded onto
    (`own_grid`, zero points kept); returns the checkpoint size in GB. Layers at `baseline_bits` stay FP16."""
    require_bits_only(plan, "the compressed-tensors export")
    bits_of = {lp.layer: lp.bit_width for lp in plan.layers}
    if bad := sorted({b for b in bits_of.values() if b < baseline_bits and b not in BITS}):
        raise ValueError(f"{bad}-bit layers have no compressed-tensors packing here (only {BITS})")
    qc = quant_config(plan, None, group_size, 0, baseline_bits, symmetric=False)
    if not qc["config_groups"]:
        raise ValueError(f"no layer below {baseline_bits} bits; nothing to export in compressed-tensors format")
    save_tensors(model, bits_of, baseline_bits, quantize_linear_own, group_size, out_dir)
    cfg = model.config.to_dict()
    cfg["quantization_config"] = qc
    cfg["torch_dtype"] = "float16"
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    tokenizer.save_pretrained(out_dir)
    return (out_dir / "model.safetensors").stat().st_size / 1e9
