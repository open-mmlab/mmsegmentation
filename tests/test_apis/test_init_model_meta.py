# Copyright (c) OpenMMLab. All rights reserved.
"""Regression tests for init_model's legacy checkpoint metadata handling.

See https://github.com/open-mmlab/mmsegmentation/issues/2039 : checkpoints
saved by custom datasets may carry ``CLASSES`` in their meta but no
``PALETTE``; ``init_model`` used to raise ``KeyError`` on such checkpoints.
"""
from unittest.mock import MagicMock, patch

from mmengine import Config

from mmseg.apis.inference import init_model


def _make_cfg():
    return Config(dict(model=dict(type="DummySegmentor", backbone={}),
                       test_cfg=None))


def _patch_inference(meta):
    """Patch model construction / checkpoint loading to focus on meta handling."""
    model = MagicMock()
    model.decode_head.num_classes = len(meta.get("CLASSES", []))
    return (
        patch("mmseg.apis.inference.MODELS.build", return_value=model),
        patch("mmseg.apis.inference.load_checkpoint", return_value={"meta": meta}),
        model,
    )


def test_legacy_checkpoint_without_palette():
    """A legacy meta with CLASSES but no PALETTE must not raise KeyError."""
    meta = {"CLASSES": ["bg", "fg"]}  # no PALETTE key
    build_patch, load_patch, model = _patch_inference(meta)
    with build_patch, load_patch:
        result = init_model(_make_cfg(), checkpoint="legacy.pth", device="cpu")
    assert result is model
    assert result.dataset_meta["classes"] == ["bg", "fg"]
    # palette is inferred from num_classes instead of crashing
    assert result.dataset_meta["palette"]


def test_modern_checkpoint_dataset_meta_untouched():
    """mmseg 1.x dataset_meta should be passed through unchanged."""
    meta = {"dataset_meta": {"classes": ["a", "b"], "palette": [[1, 2, 3], [4, 5, 6]]}}
    build_patch, load_patch, model = _patch_inference(meta)
    with build_patch, load_patch:
        result = init_model(_make_cfg(), checkpoint="modern.pth", device="cpu")
    assert result is model
    assert result.dataset_meta == meta["dataset_meta"]


def test_legacy_checkpoint_with_palette_preserved():
    """Legacy meta that does carry PALETTE must keep it verbatim."""
    palette = [[0, 0, 0], [255, 255, 255]]
    meta = {"CLASSES": ["bg", "fg"], "PALETTE": palette}
    build_patch, load_patch, model = _patch_inference(meta)
    with build_patch, load_patch:
        result = init_model(_make_cfg(), checkpoint="legacy.pth", device="cpu")
    assert result is model
    assert result.dataset_meta["palette"] == palette
