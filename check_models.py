"""Small CPU regression suite. No HBN recordings required."""

import tempfile
from pathlib import Path

import torch

from models import MODELS, Residual
from test_past_only import (
    test_history_never_uses_future_rt,
    test_run_boundary_resets_history,
)
from test_hbn_io import (
    test_trial_alignment_and_final_trial,
    test_discover_four_release_folders,
)


def check():
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    torch.backends.mha.set_fastpath_enabled(False)
    from objectives import pair_loss
    from multiscale import SpectralAttention

    r = torch.tensor([1, 1, 2])
    y = torch.tensor([0.3, -0.2, 0.8])
    assert pair_loss(y, y, r) < pair_loss(-y, y, r)
    assert pair_loss(y, y, torch.arange(3)) == 0
    assert pair_loss(y, y * 0, r) == 0
    a = SpectralAttention()(torch.randn(3, 11, 6, 5))
    torch.testing.assert_close(a, torch.full_like(a, 0.2))
    test_history_never_uses_future_rt()
    test_run_boundary_resets_history()
    test_trial_alignment_and_final_trial()
    with tempfile.TemporaryDirectory() as tmp:
        test_discover_four_release_folders(Path(tmp))
    x = torch.randn(4, 11, 6, 5)
    valid = torch.arange(11)[None] >= torch.tensor([9, 6, 3, 0])[:, None]
    b = torch.randn(4, 8)
    for name in MODELS:
        model = Residual(name)
        y = model(x, valid, b)
        assert y.shape == (4, 2) and torch.isfinite(y).all()
        y.square().mean().backward()
        for p in model.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()
        model.eval()
        with torch.no_grad():
            baseline = model(x, valid, b)
            changed = x.clone()
            changed[~valid] = 100
            torch.testing.assert_close(model(changed, valid, b), baseline)
            changed[:, :-1] = torch.randn_like(changed[:, :-1])
            after = model(changed, valid, b)
            if name in (
                "behavior",
                "behavior_rank",
                "flat_mlp",
                "graph_current",
                "ms_current",
            ):
                torch.testing.assert_close(after, baseline)
            else:
                assert not torch.allclose(after, baseline)
        print(name, sum(p.numel() for p in model.parameters()), "OK")


if __name__ == "__main__":
    check()
