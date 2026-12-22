import types

import pytest
import torch
import torch.nn.functional as F

from samexporter.export_cutie import (
    export_cutie,
    onnx_friendly_aux_mask,
    onnx_friendly_downsample_groups,
)


def _aggregate(prob, dim):
    # Same as cutie.utils.tensor_utils.aggregate, without the autocast guard.
    new_prob = torch.cat(
        [torch.prod(1 - prob, dim=dim, keepdim=True), prob], dim
    ).clamp(1e-7, 1 - 1e-7)
    return torch.log(new_prob / (1 - new_prob))


def _reference_aux_mask(self, logits, selector):
    # Upstream Cutie QueryTransformer._get_aux_mask, with in-place indexing.
    prob = logits.sigmoid() if selector is None else logits.sigmoid() * selector
    logits = _aggregate(prob, dim=1)
    is_foreground = logits[:, 1:] >= logits.max(dim=1, keepdim=True)[0]
    foreground_mask = is_foreground.bool().flatten(start_dim=2)
    aux_fg = (
        (~foreground_mask)
        .unsqueeze(2)
        .unsqueeze(2)
        .repeat(1, 1, self.num_heads, self.num_queries // 2, 1)
        .flatten(start_dim=0, end_dim=2)
    )
    aux_bg = (
        foreground_mask.unsqueeze(2)
        .unsqueeze(2)
        .repeat(1, 1, self.num_heads, self.num_queries // 2, 1)
        .flatten(start_dim=0, end_dim=2)
    )
    aux_mask = torch.cat([aux_fg, aux_bg], dim=1)
    aux_mask[torch.where(aux_mask.sum(-1) == aux_mask.shape[-1])] = False
    return aux_mask


@pytest.mark.parametrize("selector", [None, torch.ones(1, 2, 1, 1)])
def test_aux_mask_matches_upstream(selector):
    torch.manual_seed(0)
    fake = types.SimpleNamespace(num_heads=2, num_queries=8)
    logits = torch.randn(1, 2, 6, 6) * 4
    # Make one object empty so that some queries are blocked everywhere.
    logits[:, 1] = -20
    expected = _reference_aux_mask(fake, logits, selector)
    got = onnx_friendly_aux_mask(_aggregate)(fake, logits, selector)
    assert got.dtype == torch.bool
    assert torch.equal(got, expected)


@pytest.mark.parametrize("ratio", [1 / 2, 1 / 4])
def test_downsample_matches_area_interpolation(ratio):
    g = torch.randn(1, 3, 8, 32, 32)
    expected = F.interpolate(g.flatten(0, 1), scale_factor=ratio, mode="area")
    got = onnx_friendly_downsample_groups(g, ratio=ratio)
    assert got.shape == (1, 3, 8, *expected.shape[-2:])
    assert torch.allclose(got.flatten(0, 1), expected, atol=1e-6)


def test_downsample_rejects_non_integer_factor():
    with pytest.raises(ValueError):
        onnx_friendly_downsample_groups(torch.zeros(1, 1, 1, 8, 8), ratio=0.3)


@pytest.mark.parametrize("image_size", [100, 0, -16])
def test_image_size_must_be_positive_multiple_of_16(tmp_path, image_size):
    with pytest.raises(ValueError):
        export_cutie(str(tmp_path), "unused.pth", image_size=image_size)
