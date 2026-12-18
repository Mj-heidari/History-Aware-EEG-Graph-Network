"""Small CPU tests, independent of the dataset."""

from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from history import history, memory
from network import VARIANTS, ResponseMemory
from rt_pipeline import sequences
import run


def check():
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    torch.backends.mha.set_fastpath_enabled(False)
    m = pd.DataFrame(
        [
            dict(
                release=r,
                subject=f"{r}_{s}",
                run=1,
                onset=5 * j + 3,
                rt=0.4 + 0.015 * j,
                correct=j % 2,
            )
            for r in run.RELEASES
            for s in range(3)
            for j in range(14)
        ]
    )
    m, x, mask, _ = sequences(m, np.random.default_rng(42).normal(size=(len(m), 6, 10)))
    a = history(m)
    mem = memory(m, mask)
    changed = m.copy()
    changed.loc[6, ["rt", "correct"]] = [1.2, 1]
    pd.testing.assert_frame_equal(history(changed).iloc[:7], a.iloc[:7])
    np.testing.assert_array_equal(memory(changed, mask)[:7], mem[:7])
    assert np.isclose(mem[12, -1, 0], np.log(m.rt.iloc[11]))
    assert np.isclose(a.median_5.iloc[12], np.log(m.rt.iloc[7:12]).median())
    assert np.all(mem[14] == 0)
    inputs = [torch.tensor(t[1:12]) for t in (x, mask, a.fillna(0).to_numpy("f"), mem)]
    for name in VARIANTS:
        net = ResponseMemory(name, a.shape[1])
        net(*inputs).sum().backward()
        assert all(
            w.grad is not None and torch.isfinite(w.grad).all()
            for w in net.parameters()
        )
        net.eval()
        with torch.no_grad():
            baseline = net(*inputs)
            new = inputs[0].clone()
            new[~inputs[1]] = 100
            torch.testing.assert_close(net(new, *inputs[1:]), baseline)
            new[-1, :-1] = new[-1, :-1].flip(0)
            revised = net(new, *inputs[1:])
            if name == "paired_graph":
                assert abs(float(revised[-1] - baseline[-1])) > 1e-7
            else:
                torch.testing.assert_close(revised, baseline)
    print("All checks passed")


if __name__ == "__main__":
    check()
