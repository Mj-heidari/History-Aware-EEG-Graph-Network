"""Equal-participant errors and paired bootstrap intervals."""

import numpy as np
import pandas as pd
from network import VARIANTS
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def summarize(frame, out):
    frame.to_csv(out / "predictions.csv", index=False)
    names = ["rolling", "squared_tree", "median_tree", *VARIANTS]
    observed = np.log(frame.rt.to_numpy())
    predicted = frame[names].to_numpy()
    if not np.isfinite(predicted).all():
        raise ValueError("Invalid prediction")
    rows = []
    for j, key in enumerate(names):
        r = frame[["subject", "release"]].copy()
        r["model"] = key
        r["mae"] = abs(predicted[:, j] - observed)
        r["mae_ms"] = 1000 * abs(np.exp(predicted[:, j]) - frame.rt.values)
        r["mse"] = (predicted[:, j] - observed) ** 2
        rows.append(r)
    scores = pd.concat(rows).groupby(["model", "release", "subject"]).mean()
    scores["rmse"] = np.sqrt(scores.pop("mse"))
    scores.to_csv(out / "participants.csv")
    scores.groupby(level=[0, 1]).mean().to_csv(out / "by_release.csv")
    table = scores.groupby(level=0).mean().sort_values("mae")
    table.to_csv(out / "metrics.csv")
    print(table)
    rows = []
    for metric in ("mae", "mae_ms"):
        w = scores[metric].unstack("model")
        idx = np.random.default_rng(2026).integers(len(w), size=(5000, len(w)))
        for n in names[:-1]:
            delta = (w.paired_graph - w[n]).values
            lo, hi = np.quantile(delta[idx].mean(1), [0.025, 0.975])
            rows.append([metric, n, delta.mean(), lo, hi, (delta < 0).mean()])
    d = pd.DataFrame(
        rows, columns=["metric", "control", "delta", "low", "high", "fraction_improved"]
    )
    d.to_csv(out / "paired.csv", index=False)
    a = d[d.metric == "mae_ms"]
    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    ax.axvline(0, ls="--", color="gray")
    ax.hlines(a.control, a.low, a.high, color="#206481", lw=2)
    ax.scatter(a.delta, a.control, color="#a64828")
    ax.set_xlabel("Paired graph minus control MAE (ms), 95% participant interval")
    for suffix in ("svg", "pdf", "png"):
        fig.savefig(out / f"comparison.{suffix}", dpi=250)
    plt.close(fig)
