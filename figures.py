import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from settings import RELEASES


def save(fig, out, name):
    for suffix in ("svg", "pdf", "png"):
        fig.savefig(out / f"{name}.{suffix}", dpi=220)
    plt.close(fig)


def plots(out):
    t = pd.read_csv(out / "metrics.csv").sort_values("mae")
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.8), sharey=True, layout="constrained")
    for ax, k, label in zip(
        axes, ["mae_ms", "auroc", "ap"], ["MAE (ms)", "AUROC", "Average precision"]
    ):
        ax.scatter(
            t[k],
            t.model,
            color=["#AB4B29" if n == "graph_ssl" else "#166278" for n in t.model],
        )
        ax.set_xlabel(label)
        ax.grid(axis="y", alpha=0.2)
    axes[0].invert_yaxis()
    save(fig, out, "performance")
    a = np.stack([np.load(out / r / "attribution.npy") for r in RELEASES])
    scale = a.mean(axis=(2, 3), keepdims=True)
    a = (a / np.maximum(scale, 1e-12)).mean(0)
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.8), layout="constrained")
    for v, ax, title in zip(a, axes, ["Log RT", "Slow-response log odds"]):
        im = ax.imshow(
            v,
            aspect="auto",
            extent=[-v.shape[1] / 100, 0, 128.5, 0.5],
            cmap="viridis",
            vmax=max(1, np.quantile(v, 0.99)),
        )
        ax.set_title(title)
        ax.set_ylabel("Electrode number")
        ax.set_xlabel("Time from change (s)")
        fig.colorbar(im, ax=ax, label="Relative |input × gradient|")
    save(fig, out, "attribution")
    pd.DataFrame(
        {
            "electrode": [f"E{i+1}" for i in range(a.shape[1])],
            "rt": a[0].mean(1),
            "slow": a[1].mean(1),
        }
    ).to_csv(out / "electrodes.csv", index=False)
    pd.DataFrame(
        {
            "seconds": np.arange(-a.shape[2], 0) / 100,
            "rt": a[0].mean(0),
            "slow": a[1].mean(0),
        }
    ).to_csv(out / "time.csv", index=False)
