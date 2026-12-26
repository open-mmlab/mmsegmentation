# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

from mmseg.models.losses import FocalLoss


@pytest.mark.parametrize('num_classes', [1, 3])
def test_focal_loss_cpu_class_indices(num_classes):
    pred = torch.randn(1, num_classes, 2, 2, requires_grad=True)
    target = torch.tensor([[[0, 1], [num_classes - 1, 255]]])
    loss_fn = FocalLoss(reduction='none')
    loss = loss_fn(pred, target)

    # Compare with explicit targets on valid pixels only.
    classes = [1] if num_classes == 1 else range(num_classes)
    expected_target = torch.stack([target == c for c in classes], dim=1)
    expected = loss_fn(pred, expected_target.float())
    expected[:, :, 1, 1] = 0
    torch.testing.assert_close(loss, expected)

    loss.sum().backward()
    assert torch.isfinite(pred.grad).all()
    assert torch.count_nonzero(pred.grad[:, :, 1, 1]) == 0
