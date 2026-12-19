"""Small CPU checks. No recordings or output directory required."""

import numpy as np
import pandas as pd
import torch
from history import make_targets
from raw_data import window
from events import trial_table
from models import Forecast
from settings import MODELS, CHANNELS, SAMPLES
from train import proxy


def check():
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    events = pd.DataFrame(
        {
            "onset": [0.1, 3.3, 4.1],
            "value": ["contrastTrial_start", "left_target", "left_buttonPress"],
        }
    )
    t, _ = trial_table(events, min_rt=0.15, max_rt=2.4)
    np.testing.assert_allclose(t.foreperiod, [3.2])
    f = pd.DataFrame(
        {
            "release": "R4",
            "subject": "a",
            "run": np.repeat([1, 2], 10),
            "rt": np.linspace(0.4, 1.8, 20),
            "correct": 1,
            "onset": np.arange(20) * 6,
        }
    )
    b, y = make_targets(f)
    assert np.isnan(y[:5]).all() and np.isnan(y[10:15]).all() and y[5] == 1
    f.loc[6, ["rt", "correct"]] = [0.2, 0]
    new, changed = make_targets(f)
    pd.testing.assert_frame_equal(b.iloc[:7], new.iloc[:7])
    assert changed[6] == 0 and y[6] == 1
    pd.testing.assert_frame_equal(b.iloc[10:], new.iloc[10:])
    raw = np.random.default_rng(1).normal(0, 20, (CHANNELS, SAMPLES))
    scale = np.full(CHANNELS, 15.0)
    v, next_scale = window(raw, scale)
    assert v.shape == raw.shape and not np.allclose(next_scale, scale)
    assert np.all(scale == 15.0)
    x = torch.randn(4, CHANNELS, SAMPLES)
    x[:, 0] = 0
    assert proxy(x).shape == (4, 5)
    features = torch.randn(4, 24)
    for name in MODELS:
        net = Forecast(name, 24)
        pred = net(x, features)
        assert pred.shape == (4, 2) and torch.isfinite(pred).all()
        pred.square().sum().backward()
        assert all(
            w.grad is not None and torch.isfinite(w.grad).all()
            for w in net.parameters()
        )
        net.eval()
        with torch.no_grad():
            p = net(x, features)
            q = net(x * 0, features)
            if name == "behavior":
                torch.testing.assert_close(p, q)
            else:
                assert not torch.allclose(p, q)
        print(name, sum(w.numel() for w in net.parameters()), "OK")
    print("Checks passed")


if __name__ == "__main__":
    check()
