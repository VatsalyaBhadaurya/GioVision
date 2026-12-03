import torch

from src.training.losses import CombinedLoss, DiceLoss, build_loss


def test_dice_perfect_prediction_is_low():
    target = torch.zeros(2, 8, 8, dtype=torch.long)
    target[:, :4] = 1
    logits = torch.full((2, 3, 8, 8), -10.0)
    logits[:, 0, 4:, :] = 10.0  # predict class 0 where target==0
    logits[:, 1, :4, :] = 10.0  # predict class 1 where target==1
    loss = DiceLoss(ignore_index=255)(logits, target)
    assert loss.item() < 0.05


def test_dice_ignore_index_masked():
    target = torch.full((1, 4, 4), 255, dtype=torch.long)  # everything ignored
    logits = torch.randn(1, 3, 4, 4)
    loss = DiceLoss(ignore_index=255)(logits, target)
    assert torch.isfinite(loss)


def test_combined_loss_runs_and_backprops():
    logits = torch.randn(2, 4, 16, 16, requires_grad=True)
    target = torch.randint(0, 4, (2, 16, 16))
    target[0, 0, 0] = 255
    loss = CombinedLoss(ignore_index=255)(logits, target)
    loss.backward()
    assert torch.isfinite(loss)
    assert logits.grad is not None


def test_build_loss_variants():
    for t in ("ce", "dice", "combined"):
        fn = build_loss({"type": t}, ignore_index=255)
        out = fn(torch.randn(1, 3, 8, 8), torch.randint(0, 3, (1, 8, 8)))
        assert torch.isfinite(out)
