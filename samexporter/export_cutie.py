"""Export Cutie (video object segmentation) sub-networks to ONNX.

Cutie (https://github.com/hkchengrex/Cutie, MIT license) is not a SAM-style
encoder/prompt-decoder model: it propagates masks through a video with a
memory bank. This exporter therefore does not plug into the SAM inference
contract of this package. It exports the four learned sub-networks of a Cutie
checkpoint as separate ONNX files so that a runtime can drive them:

* ``image_encoder``  : image -> multi-scale features and memory key
* ``mask_encoder``   : image, features, sensory, masks -> memory value, ...
* ``memory_post``    : pixel fusion + object transformer after memory readout
* ``mask_decoder``   : features, memory readout, sensory -> mask logits/probs

Memory management and the pixel-memory attention (``InferenceCore`` /
``MemoryManager`` in Cutie) are plain tensor operations and are left to the
runtime. Cutie itself is an optional dependency: point ``--cutie-root`` at a
checkout of the upstream repository, or install it so ``import cutie`` works.
"""

import argparse
import contextlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

OUTPUT_NAMES = ("image_encoder", "mask_encoder", "memory_post", "mask_decoder")


def import_cutie(cutie_root: str | None = None):
    """Import the upstream ``cutie`` package, optionally from a checkout."""
    if cutie_root:
        root = str(Path(cutie_root).resolve())
        if root not in sys.path:
            sys.path.insert(0, root)
    try:
        import cutie
        from cutie.model import modules
        from cutie.model.cutie import CUTIE
        from cutie.model.transformer import object_transformer
        from cutie.utils.tensor_utils import aggregate
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "Cutie is required for this exporter. Clone "
            "https://github.com/hkchengrex/Cutie and pass --cutie-root, or "
            "install it so that `import cutie` works."
        ) from exc
    if cutie_root:
        loaded_from = Path(list(cutie.__path__)[0]).resolve()
        if Path(root) not in loaded_from.parents:
            raise ImportError(
                f"`cutie` was already imported from {loaded_from}, "
                f"not from --cutie-root {root}"
            )
    return SimpleNamespace(
        package=cutie,
        CUTIE=CUTIE,
        modules=modules,
        object_transformer=object_transformer,
        aggregate=aggregate,
    )


def onnx_friendly_downsample_groups(g, ratio=1 / 2, mode="area", align_corners=None):
    """Area downsampling by an integer factor as ``avg_pool2d``.

    Upstream calls ``F.interpolate(mode="area")``, which the ONNX exporter
    lowers to adaptive pooling and rejects when the size is not constant. For
    an integer factor on a divisible size both give the same result.
    """
    factor = round(1 / ratio)
    if mode != "area" or abs(factor * ratio - 1) > 1e-6:
        raise ValueError("only integer-factor area downsampling is supported")
    batch_size, num_objects = g.shape[:2]
    g = torch.nn.functional.avg_pool2d(g.flatten(start_dim=0, end_dim=1), factor)
    return g.view(batch_size, num_objects, *g.shape[1:])


def onnx_friendly_aux_mask(aggregate):
    """Return a ``QueryTransformer._get_aux_mask`` without in-place indexing.

    Same computation as upstream Cutie (MIT, Copyright (c) Ho Kei Cheng), except
    the final ``aux_mask[torch.where(...)] = False`` in-place index assignment,
    which does not export cleanly, is replaced with ``torch.where``.
    """

    def _get_aux_mask(self, logits: torch.Tensor, selector: torch.Tensor):
        if selector is None:
            prob = logits.sigmoid()
        else:
            prob = logits.sigmoid() * selector
        logits = aggregate(prob, dim=1)

        is_foreground = logits[:, 1:] >= logits.max(dim=1, keepdim=True)[0]
        foreground_mask = is_foreground.bool().flatten(start_dim=2)
        inv_foreground_mask = ~foreground_mask
        inv_background_mask = foreground_mask

        aux_foreground_mask = (
            inv_foreground_mask.unsqueeze(2)
            .unsqueeze(2)
            .repeat(1, 1, self.num_heads, self.num_queries // 2, 1)
            .flatten(start_dim=0, end_dim=2)
        )
        aux_background_mask = (
            inv_background_mask.unsqueeze(2)
            .unsqueeze(2)
            .repeat(1, 1, self.num_heads, self.num_queries // 2, 1)
            .flatten(start_dim=0, end_dim=2)
        )
        aux_mask = torch.cat([aux_foreground_mask, aux_background_mask], dim=1)

        # A query that would be blocked everywhere is unblocked instead.
        fully_blocked = (aux_mask.sum(-1) == aux_mask.shape[-1]).unsqueeze(-1)
        aux_mask_int = aux_mask.to(torch.int32)
        aux_mask = torch.where(
            fully_blocked, torch.zeros_like(aux_mask_int), aux_mask_int
        ).to(torch.bool)
        return aux_mask

    return _get_aux_mask


@contextlib.contextmanager
def onnx_friendly_cutie(cutie):
    """Temporarily swap the two Cutie functions that do not export to ONNX."""
    cls = cutie.object_transformer.QueryTransformer
    original_aux_mask = cls._get_aux_mask
    original_downsample = cutie.modules.downsample_groups
    cls._get_aux_mask = onnx_friendly_aux_mask(cutie.aggregate)
    cutie.modules.downsample_groups = onnx_friendly_downsample_groups
    try:
        yield
    finally:
        cls._get_aux_mask = original_aux_mask
        cutie.modules.downsample_groups = original_downsample


class ImageEncoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        (f16, f8, f4), pix_feat = self.model.encode_image(image)
        key, shrinkage, selection = self.model.transform_key(f16)
        return f16, f8, f4, pix_feat, key, shrinkage, selection


class MaskEncoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image, pix_feat, sensory, masks):
        mask_value, new_sensory, obj_summaries, _ = self.model.encode_mask(
            image, pix_feat, sensory, masks
        )
        return mask_value, new_sensory, obj_summaries


class MemoryPost(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(
        self, pix_feat, pixel_readout, sensory, last_mask, obj_memory, selector
    ):
        pixel_readout = self.model.pixel_fusion(
            pix_feat, pixel_readout, sensory, last_mask
        )
        mem_readout, _ = self.model.readout_query(
            pixel_readout, obj_memory, selector=selector
        )
        return mem_readout


class MaskDecoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, f16, f8, f4, memory_readout, sensory):
        new_sensory, logits, prob = self.model.segment(
            [f16, f8, f4], memory_readout, sensory, selector=None, update_sensory=True
        )
        return new_sensory, logits, prob


def load_cutie(cutie, checkpoint: str | None, model_type: str):
    """Build a Cutie model from the upstream Hydra config and load weights.

    ``checkpoint=None`` keeps random weights (only useful for tests).
    """
    from hydra import compose, initialize_config_dir

    config_dir = os.path.join(list(cutie.package.__path__)[0], "config")
    # Raises if the caller already initialized Hydra, instead of clearing it.
    with initialize_config_dir(
        version_base="1.3.2", config_dir=config_dir, job_name="samexporter_cutie"
    ):
        cfg = compose(config_name="eval_config", overrides=[f"model={model_type}"])
    model = cutie.CUTIE(cfg).eval()
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state = state.get("model", state)
        # Cutie loads with strict=False, so check that the checkpoint matches.
        missing = sorted(set(model.state_dict()) - set(state))
        if missing:
            raise ValueError(
                f"{checkpoint} is not a Cutie {model_type} checkpoint: "
                f"{len(missing)} weights missing, e.g. {missing[:3]}"
            )
        model.load_weights(state)
    return model


def example_inputs(model, image_size: int, num_objects: int = 1):
    """Dummy tensors with the shapes each sub-network expects."""
    h = w = image_size
    image = torch.randn(1, 3, h, w)
    with torch.no_grad():
        f16, f8, f4, pix_feat, *_ = ImageEncoder(model)(image)
    stride16 = (h // 16, w // 16)
    num_queries = model.cfg.model.object_transformer.num_queries
    return {
        "image_encoder": (image,),
        "mask_encoder": (
            image,
            pix_feat,
            torch.randn(1, num_objects, model.sensory_dim, *stride16),
            torch.rand(1, num_objects, h, w),
        ),
        "memory_post": (
            pix_feat,
            torch.randn(1, num_objects, model.value_dim, *stride16),
            torch.randn(1, num_objects, model.sensory_dim, *stride16),
            torch.rand(1, num_objects, h, w),
            torch.randn(1, num_objects, 1, num_queries, model.embed_dim + 1),
            torch.ones(1, num_objects, 1, 1),
        ),
        "mask_decoder": (
            f16,
            f8,
            f4,
            torch.randn(1, num_objects, model.embed_dim, *stride16),
            torch.randn(1, num_objects, model.sensory_dim, *stride16),
        ),
    }


IO_NAMES = {
    "image_encoder": (
        ["image"],
        ["f16", "f8", "f4", "pix_feat", "key", "shrinkage", "selection"],
    ),
    "mask_encoder": (
        ["image", "pix_feat", "sensory", "masks"],
        ["mask_value", "new_sensory", "obj_summaries"],
    ),
    "memory_post": (
        ["pix_feat", "pixel_readout", "sensory", "last_mask", "obj_memory", "selector"],
        ["mem_readout"],
    ),
    "mask_decoder": (
        ["f16", "f8", "f4", "memory_readout", "sensory"],
        ["new_sensory", "logits", "prob"],
    ),
}

WRAPPERS = {
    "image_encoder": ImageEncoder,
    "mask_encoder": MaskEncoder,
    "memory_post": MemoryPost,
    "mask_decoder": MaskDecoder,
}


def export_cutie(
    output_dir: str,
    checkpoint: str,
    model_type: str = "base",
    image_size: int = 480,
    opset: int = 17,
    cutie_root: str | None = None,
) -> list[str]:
    """Export the four Cutie sub-networks and return the written paths.

    ``image_size`` must be a multiple of 16; the exported graphs have a fixed
    input size.
    """
    if image_size <= 0 or image_size % 16:
        raise ValueError("image_size must be a positive multiple of 16")
    cutie = import_cutie(cutie_root)
    model = load_cutie(cutie, checkpoint, model_type)
    os.makedirs(output_dir, exist_ok=True)
    inputs = example_inputs(model, image_size)
    written = []
    with onnx_friendly_cutie(cutie), torch.no_grad():
        for name in OUTPUT_NAMES:
            path = os.path.join(output_dir, f"cutie_{model_type}_{name}.onnx")
            input_names, output_names = IO_NAMES[name]
            torch.onnx.export(
                WRAPPERS[name](model),
                inputs[name],
                path,
                opset_version=opset,
                input_names=input_names,
                output_names=output_names,
                dynamo=False,
            )
            written.append(path)
            print(f"Exported {path}")
    return written


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--checkpoint", required=True, help="Cutie .pth checkpoint")
    parser.add_argument("--model-type", default="base", choices=["base", "small"])
    parser.add_argument("--image-size", type=int, default=480)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument(
        "--cutie-root", help="Path to a checkout of github.com/hkchengrex/Cutie"
    )
    args = parser.parse_args(argv)
    export_cutie(
        args.output,
        checkpoint=args.checkpoint,
        model_type=args.model_type,
        image_size=args.image_size,
        opset=args.opset,
        cutie_root=args.cutie_root,
    )


if __name__ == "__main__":
    main()
