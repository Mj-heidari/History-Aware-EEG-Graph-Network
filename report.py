import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def report(frame, preds, variances, out):
    frame = frame.copy()
    y = np.log(frame.rt.to_numpy())
    frame["observed_deviation"] = y - preds["median"]
    rows = []
    for name, p in preds.items():
        frame[name + "_log_rt"] = p
        frame[name + "_deviation"] = p - preds["median"]
        err = y - p
        raw = 1000 * (frame.rt.to_numpy() - np.exp(p))
        temp = frame[["subject", "release"]].copy()
        temp["mae"] = abs(err)
        temp["mse"] = err**2
        temp["mae_ms"] = abs(raw)
        temp["mse_ms"] = raw**2
        temp["model"] = name
        if name in variances:
            var = variances[name]
            frame[name + "_variance"] = var
            temp["coverage90"] = (abs(err) <= 1.644854 * np.sqrt(var)).astype(float)
            temp["nll"] = 0.5 * (np.log(2 * np.pi * var) + err**2 / var)
        rows.append(temp)
    frame.to_csv(out / "predictions.csv", index=False)
    trials = pd.concat(rows)
    group = trials.groupby(["model", "release", "subject"])
    scores = group.mean(numeric_only=True)
    scores["n"] = group.size()
    for unit in ("", "_ms"):
        scores["rmse" + unit] = np.sqrt(scores.pop("mse" + unit))
    scores.to_csv(out / "participants.csv")
    scores.groupby(level=["model", "release"]).mean().to_csv(out / "by_release.csv")
    table = scores.groupby(level="model").mean().drop(columns="n")
    table["pooled_mae"] = trials.groupby("model").mae.mean()
    table["subjects"] = frame.subject.nunique()
    table["trials"] = len(frame)
    table.to_csv(out / "metrics.csv")
    paired = scores.mae.unstack("model")
    rng = np.random.default_rng(2026)
    idx = rng.integers(len(paired), size=(5000, len(paired)))
    diffs = []
    for name in paired.columns:
        if name == "graph_change":
            continue
        d = (paired.graph_change - paired[name]).to_numpy()
        lo, hi = np.quantile(d[idx].mean(1), [0.025, 0.975])
        diffs.append([name, d.mean(), lo, hi, (d < 0).mean()])
    diff = pd.DataFrame(
        diffs, columns=["control", "delta_mae", "low", "high", "fraction_improved"]
    )
    diff.to_csv(out / "paired.csv", index=False)
    d = (paired.graph_history - paired.graph_current).to_numpy()
    lo, hi = np.quantile(d[idx].mean(1), [0.025, 0.975])
    pd.DataFrame([dict(delta_mae=d.mean(), low=lo, high=hi)]).to_csv(
        out / "history_minus_current.csv", index=False
    )
    contrasts = []
    for metric in ("mae", "mae_ms"):
        wide = scores[metric].unstack("model")
        for model in ("ms_graph", "graph_change", "graph_history"):
            for control in wide.columns:
                if model == control:
                    continue
                delta = (wide[model] - wide[control]).to_numpy()
                lo, hi = np.quantile(delta[idx].mean(axis=1), [0.025, 0.975])
                contrasts.append(
                    dict(
                        model=model,
                        control=control,
                        metric=metric,
                        delta=delta.mean(),
                        low=lo,
                        high=hi,
                        fraction_improved=(delta < 0).mean(),
                    )
                )
    comparisons = pd.DataFrame(contrasts)
    comparisons.to_csv(out / "contrasts.csv", index=False)
    diff = comparisons.query("model == 'ms_graph' and metric == 'mae_ms'").sort_values(
        "delta"
    )
    table = table.sort_values("mae_ms", ascending=False)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    ax[0].barh(
        table.index,
        table.mae_ms,
        color=["#bd5429" if n == "ms_graph" else "#245c77" for n in table.index],
    )
    ax[0].set_xlabel("Mean participant MAE (ms)")
    ax[1].axvline(0, color="gray", ls="--")
    ax[1].hlines(diff.control, diff.low, diff.high, color="#245c77")
    ax[1].scatter(diff.delta, diff.control, color="#bd5429")
    ax[1].set_xlabel("Multiscale graph − control MAE (ms), 95% paired CI")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    for ext in ["pdf", "png", "svg"]:
        fig.savefig(out / ("comparison." + ext), dpi=300)
    plt.close(fig)
    print(table.round(5).to_string())
