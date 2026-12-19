"""Weight-only vLLM export that keeps each technique's own rounding grid (ct_export.own_grid / export_weights):
the file must hold the same weights as the HF model, not a re-rounded copy (the symmetric GPTQ re-rounding raised
the vLLM perplexity of OmniQuant 11.25 -> 12.96 and of RTN 10.44 -> 11.10)."""

import json

import pytest
import torch

from sdf.eval import ct_export as c
from sdf.stage0.sensitivity import round_to_nearest
from sdf.stages.weights import _scaled_rtn
from sdf.stages.weights_a import _grouped, _ste_quant
from test_wxay_export import M, Tok, wplan


def vllm_dequant(t: dict, bits: int) -> torch.Tensor:
    """The weight vLLM computes from the file, written from vLLM 0.31's compressed-tensors WNA16 layout: weight_packed
    unpacked along the inputs, weight_zero_point (out*bits/32, groups) unpacked along the outputs (Marlin reads it as
    unpack_cols(zp.t(), bits, groups, out)), then (q - zero) * scale per group."""
    out_f, in_f = t["weight_shape"].tolist()
    per, mask = 32 // bits, 2 ** bits - 1
    w = t["weight_packed"].to(torch.int64) & 0xFFFFFFFF
    q = torch.stack([(w >> (bits * k)) & mask for k in range(per)], -1).reshape(out_f, in_f)
    zt = t["weight_zero_point"].t().to(torch.int64) & 0xFFFFFFFF  # (groups, out/per)
    z = torch.zeros(zt.shape[0], out_f, dtype=torch.int64)
    for i in range(per):  # unpack_cols: column j*per+i is bits i*bits.. of word j
        z[:, i::per] = (zt >> (bits * i)) & mask
    scale = t["weight_scale"].float()
    groups = scale.shape[1]
    return ((q.reshape(out_f, groups, -1) - z.t()[..., None]).float() * scale[..., None]).reshape(out_f, in_f)


def _w(out_f=64, in_f=256, seed=0):
    return torch.randn(out_f, in_f, generator=torch.Generator().manual_seed(seed)) * 0.05


def _same_as_hf(rounded: torch.Tensor, bits: int, gs: int) -> tuple[torch.Tensor, torch.Tensor]:
    hf = rounded.half()  # the model holds FP16 weights
    t = c.quantize_linear_own(hf, bits, gs)
    return vllm_dequant(t, bits), hf.float()


@pytest.mark.parametrize("bits", c.BITS)
@pytest.mark.parametrize("gs", [128, 64, -1])
def test_rtn_grid_is_kept_exactly(bits, gs):
    rounded = round_to_nearest(_w(), bits, gs, int_zero=True)
    q, scale, zero, kept = c.own_grid(rounded.half(), bits, gs)
    assert kept.all() and q.min() >= 0 and q.max() <= 2 ** bits - 1
    got, hf = _same_as_hf(rounded, bits, gs)
    # same levels; only the FP16 storage of the scale (2^-11 of a weight) and of the HF weight itself differ
    assert (got - hf).abs().max() <= 2 ** -9 * hf.abs().max()
    sym = c.quantize_linear(hf, bits, gs)  # the old symmetric re-rounding moves the weights much more
    from sdf.eval.gptq_export import symmetric_grid
    sq, ss = symmetric_grid(hf, bits, gs)
    g = hf.shape[1] if gs <= 0 else gs
    old = ((sq - 2 ** (bits - 1)).reshape(hf.shape[0], -1, g) * ss[..., None]).reshape(hf.shape)
    assert (old - hf).abs().max() > (10 if bits < 8 else 3) * (got - hf).abs().max()


@pytest.mark.parametrize("bits", [4, 8])
def test_clipped_learned_grid_is_kept(bits):  # OmniQuant / EfficientQAT: shrunk min/max, whole zero point
    W = _grouped(_w(seed=1), 128)
    hi, lo = W.amax(-1, keepdim=True) * 0.8, W.amin(-1, keepdim=True) * 0.7
    scale = (hi - lo) / (2 ** bits - 1)
    rounded = _ste_quant(W, scale, -lo / scale, bits, True).reshape(64, 256)
    assert c.own_grid(rounded.half(), bits, 128)[3].all()
    got, hf = _same_as_hf(rounded, bits, 128)
    assert (got - hf).abs().max() <= 2 ** -9 * hf.abs().max()


def test_pruned_zeros_and_empty_groups_stay_zero():
    w = _w(seed=2)
    w[:, :40] = 0  # pruned weights
    w[:8] = 0  # whole rows (and so whole groups) pruned
    rounded = round_to_nearest(w, 4, 128, int_zero=True)
    q, scale, zero, kept = c.own_grid(rounded.half(), 4, 128)
    assert kept.all()
    got, hf = _same_as_hf(rounded, 4, 128)
    assert torch.equal(got[hf == 0], torch.zeros_like(got[hf == 0]))
    assert (got - hf).abs().max() <= 2 ** -9 * hf.abs().max()


def test_a_group_with_unused_neighbour_levels_still_fits():  # smallest gap 2 steps, odd ones elsewhere
    s = 0.01
    row = torch.tensor([-8, -6, -4, -2, 0, 2, 4, 7] * 16, dtype=torch.float32) * s
    w = row.repeat(32, 1)
    q, scale, zero, kept = c.own_grid(w.half(), 4, 128)
    assert kept.all()
    assert torch.allclose(scale, torch.full_like(scale, s), rtol=1e-3)


def test_a_non_uniform_grid_falls_back_to_min_max_rounding():  # AWQ: round(W s) / s, s per input column
    w = _w(seed=3)
    s = torch.rand(256, generator=torch.Generator().manual_seed(4)) + 0.5
    rounded = _scaled_rtn(w, s, 4, 128, True)
    q, scale, zero, kept = c.own_grid(rounded.half(), 4, 128)
    assert not kept.any()
    got, hf = _same_as_hf(rounded, 4, 128)
    step = scale.repeat_interleave(128, dim=1)  # re-rounded: within half a step of the HF weight
    assert ((got - hf).abs() <= 0.5 * step * 1.01).all()


def test_three_bits_and_bad_shapes_are_refused(tmp_path):
    with pytest.raises(ValueError, match="no compressed-tensors packing"):
        c.export_weights(M(), Tok(), wplan([3, 4, 16]), 128, tmp_path)
    with pytest.raises(ValueError, match="32-wide packing"):
        c.own_grid(torch.zeros(64, 100), 4, -1)
    with pytest.raises(ValueError, match="nothing to export"):
        c.export_weights(M(), Tok(), wplan([16, 16, 16]), 128, tmp_path)


def test_export_weights_writes_zero_points_and_the_hf_weights(tmp_path):
    from safetensors.torch import load_file

    m = M().half()
    for blk, bits in zip(m.model.layers, [4, 8]):
        blk.proj.weight.data.copy_(round_to_nearest(blk.proj.weight.data.float(), bits, 128, int_zero=True).half())
    size = c.export_weights(m, Tok(), wplan([4, 8, 16]), 128, tmp_path)
    t = load_file(tmp_path / "model.safetensors")
    qc = json.loads((tmp_path / "config.json").read_text())["quantization_config"]
    for i, bits in ((0, 4), (1, 8)):
        g = qc["config_groups"][f"layer_{i}"]
        assert g["weights"]["symmetric"] is False and g["weights"]["num_bits"] == bits
        assert g["input_activations"] is None
        part = {k.rsplit(".", 1)[1]: v for k, v in t.items() if k.startswith(f"model.layers.{i}.proj.")}
        assert part["weight_zero_point"].shape == (64 * bits // 32, 1)
        hf = m.model.layers[i].proj.weight.float()
        assert (vllm_dequant(part, bits) - hf).abs().max() <= 2 ** -9 * hf.abs().max()
    assert any(r == r"re:.*layers\.2\..*" for r in qc["ignore"]) and "lm_head" in qc["ignore"]
    assert t["model.layers.2.proj.weight"].dtype == torch.float16 and size > 0


@pytest.mark.parametrize("bits", [4, 8])
def test_the_grids_of_the_repo_techniques_are_kept(bits):  # GPTQ, OmniQuant, EfficientQAT as they round
    from torch import nn

    from sdf.stages.weights import gptq_quantize_
    from sdf.stages.weights_a import efficientqat_quantize_, omniquant_quantize_

    x = torch.randn(512, 256, generator=torch.Generator().manual_seed(5))
    H = 2 * x.T @ x / x.shape[0]
    for name, apply in (("gptq", lambda m: gptq_quantize_(m.weight, H, bits, 128)),
                        ("omniquant", lambda m: omniquant_quantize_(m, H, bits, 128, True, steps=5)),
                        ("efficientqat", lambda m: efficientqat_quantize_(m, H, bits, 128, True, 5, 1e-5, 1e-4))):
        m = nn.Linear(256, 64, bias=False)
        m.weight.data.copy_(_w(seed=6))
        apply(m)
        assert c.own_grid(m.weight.data.half(), bits, 128)[3].all(), name
        got, hf = _same_as_hf(m.weight.data, bits, 128)
        assert (got - hf).abs().max() <= 2 ** -9 * hf.abs().max(), name


def test_a_float_zero_point_is_re_rounded_not_snapped():  # weight_zero_point "float": 0 is not on the grid
    rounded = round_to_nearest(_w(seed=7), 4, 128, int_zero=False)
    q, scale, zero, kept = c.own_grid(rounded.half(), 4, 128)
    assert kept.float().mean() < 0.2  # only groups whose offset happens to be within FP16 noise of a whole step
    got, hf = _same_as_hf(rounded, 4, 128)
    step = scale.repeat_interleave(128, dim=1)
    assert ((got - hf).abs() <= 0.5 * step * 1.01).all()
    exact = kept.repeat_interleave(128, dim=1)
    assert ((got - hf).abs()[exact] <= 0.03 * step[exact] + 2 ** -10 * hf.abs()[exact]).all()


def test_levels_away_from_zero_that_need_a_negative_zero_point_are_re_rounded():
    w = (torch.arange(128) % 16 + 5).float().repeat(32, 1) * 0.01  # levels 5..20: 16 levels, all positive
    q, scale, zero, kept = c.own_grid(w.half(), 4, 128)
    assert not kept.any() and q.max() <= 15 and zero.min() >= 0
    w8 = (torch.arange(128) % 16 + 5).float().repeat(32, 1) * 0.01  # the same at 8 bits fits (zero point 0)
    q, scale, zero, kept = c.own_grid(w8.half(), 8, 128)
    assert kept.all() and (zero == 0).all()
    deq = (q.reshape(32, 1, 128) - zero[..., None]).float() * scale[..., None]
    assert (deq.reshape(32, 128) - w8.half().float()).abs().max() <= 2 ** -9 * w8.abs().max()


def test_non_finite_weights_are_refused():
    w = _w()
    w[0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN or infinite"):
        c.own_grid(w, 4, 128)
